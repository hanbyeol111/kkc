import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kkc.vision.commons import photo_focal, save_with_focal  # noqa: E402
from kkc.vision.fov import exif_fov, fov_from_focal_35mm  # noqa: E402


def _page(title="File:Room.jpg", cats=("Bedrooms",), mime="image/jpeg", lic="CC BY-SA 4.0", **exif):
    meta = {"Make": "Apple", "Model": "iPhone 13", "FocalLengthIn35mmFilm": 13} | exif
    return {"title": title, "categories": [{"title": f"Category:{c}"} for c in cats],
            "imageinfo": [{"mime": mime, "metadata": [{"name": k, "value": v} for k, v in meta.items() if v is not None],
                           "extmetadata": {"LicenseShortName": {"value": lic}}}]}


def test_photo_focal_keeps_real_camera_photos():
    assert photo_focal(_page()) == 13


def test_photo_focal_rejects_non_photos():
    assert photo_focal(_page(title="File:Akvarellmålning, sovrum.jpg")) is None  # 수채화를 찍은 사진
    assert photo_focal(_page(cats=("Bedrooms", "Paintings of interiors"))) is None
    assert photo_focal(_page(cats=("360° panoramas of bedrooms",))) is None  # 파노라마는 EXIF 화각과 다름
    assert photo_focal(_page(Make=None, Model=None)) is None  # 카메라 기록 없음 = 렌더·스캔일 수 있음
    assert photo_focal(_page(FocalLengthIn35mmFilm=None)) is None  # 화각 정답 없음
    assert photo_focal(_page(mime="image/png")) is None
    assert photo_focal(_page(lic="All rights reserved")) is None


def test_save_with_focal_roundtrip(tmp_path):
    # 위키미디어 썸네일은 EXIF가 빠지므로 초점거리를 다시 써 넣어야 train_fov가 읽는다
    p = tmp_path / "a.jpg"
    save_with_focal(Image.new("RGB", (32, 24)), 13, p)
    assert exif_fov(p) == fov_from_focal_35mm(13)
