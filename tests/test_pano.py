import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kkc.vision.fov import fov_from_focal_35mm  # noqa: E402
from kkc.vision.pano import equirect_to_persp  # noqa: E402


def _lon_pano(w=720, h=360):
    """빨강 = 경도(-180~180° → 0~255 비례가 아니라 열 번호 그대로 float), 초록 = 위도. 보간 확인용."""
    lon = np.linspace(-180, 180, w, endpoint=False) + 180 / w
    lat = np.linspace(90, -90, h, endpoint=False) - 90 / h
    return np.stack([np.tile(lon, (h, 1)), np.tile(lat[:, None], (1, w)), np.zeros((h, w))], -1)


def test_horizontal_fov_matches():
    # 35mm 환산 24mm = 수평 화각 약 73.7°. 왼쪽·오른쪽 끝 화소의 경도가 ±화각/2 여야 한다.
    fov = fov_from_focal_35mm(24)
    v = equirect_to_persp(_lon_pano(), fov, yaw_deg=0, pitch_deg=0, w=401, h=301)
    assert v[150, 200, 0] == pytest.approx(0, abs=0.6)  # 가운데 = 정면
    half = math.degrees(math.atan(math.tan(math.radians(fov / 2)) * 200 / 200.5))  # 끝 화소 '중심'의 각도
    assert v[150, 0, 0] == pytest.approx(-half, abs=0.6) and v[150, -1, 0] == pytest.approx(half, abs=0.6)


def test_yaw_and_pitch():
    v = equirect_to_persp(_lon_pano(), 60, yaw_deg=90, pitch_deg=20, w=101, h=101)
    assert v[50, 50, 0] == pytest.approx(90, abs=0.6)  # 오른쪽으로 90° 돌린 방향
    assert v[50, 50, 1] == pytest.approx(20, abs=0.6)  # 위로 20° 든 방향


def test_letterbox_keeps_aspect():
    # 찌그러뜨리면 선 기울기(화각 단서)가 바뀐다 → 비율을 지키고 남는 곳은 0(정규화 후 평균색)으로 채운다
    from PIL import Image
    from kkc.vision.fov import _to_tensor
    t = _to_tensor(Image.new("RGB", (400, 200), (255, 255, 255)))
    assert tuple(t.shape) == (3, 224, 224)
    assert t[:, :50, :].abs().max() < 0.05 and t[:, 112, :].min() > 1.5  # 위쪽은 여백, 가운데는 흰 사진


def test_standard_aspect_rejects_cropped():
    from kkc.vision.fov import standard_aspect
    assert standard_aspect((4000, 3000)) and standard_aspect((1080, 1920)) and standard_aspect((6000, 4000))
    assert not standard_aspect((1024, 700)) and not standard_aspect((1000, 1000))  # 잘라 낸 비율
