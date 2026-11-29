"""Poly Haven 실내 360° 사진(CC0) → 화각을 아는 일반 사진 여러 장 (화각 학습 데이터).

    python scripts/fetch_polyhaven.py --out ../polyhaven_photos --views 16

방·주거 공간만 고른 30개(ROOMS). 파노라마마다 방향·기울기·초점거리를 바꿔 views장을 만들고,
35mm 환산 초점거리를 EXIF로 넣어서 train_fov.py에 그대로 넣으면 된다. 초광각(0.5x급)을 많이 뽑는다.
"""
import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kkc.vision.commons import save_with_focal  # noqa: E402
from kkc.vision.fov import fov_from_focal_35mm  # noqa: E402
from kkc.vision.pano import equirect_to_persp  # noqa: E402

UA = {"User-Agent": "kkc-room-fov-student-project/0.1 (university course project)"}
# 실내 301개 중 방·주거 공간만 (이름·태그로 거른 뒤 배 라운지·무도회장·병원·크리스마스 장식 등은 손으로 뺌)
ROOMS = ["anniversary_lounge", "bathroom", "blinds", "brown_photostudio_01", "brown_photostudio_02",
         "brown_photostudio_03", "brown_photostudio_04", "brown_photostudio_05", "brown_photostudio_06",
         "brown_photostudio_07", "cabin", "cayley_interior", "combination_room", "en_suite", "fireplace",
         "glasshouse_interior", "hotel_room", "kiara_interior", "lebombo", "lythwood_lounge", "lythwood_room",
         "modern_bathroom", "old_room", "photo_studio_loft_hall", "photo_studio_london_hall", "pine_attic",
         "poly_haven_studio", "reading_room", "relax_inn_seaview_suite", "wooden_lounge"]
# 정수 mm라 EXIF에 넣어도 화각 정답이 정확하다. 앞쪽(초광각·광각)을 더 자주 뽑는다.
FOCALS = [12, 13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 32, 35]
WEIGHTS = [3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1]


def get(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT.parent / "polyhaven_photos"))
ap.add_argument("--views", type=int, default=16, help="파노라마 하나에서 만들 사진 수")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

out, cache = Path(args.out), Path(args.out) / "_pano"
cache.mkdir(parents=True, exist_ok=True)
rng = random.Random(args.seed)
rows = []
for name in ROOMS:
    src = cache / f"{name}.jpg"
    if not src.exists():
        url = json.loads(get(f"https://api.polyhaven.com/files/{name}"))["tonemapped"]["url"]
        src.write_bytes(get(url))
        time.sleep(0.5)
    info = json.loads(get(f"https://api.polyhaven.com/info/{name}"))
    pano = np.asarray(Image.open(io.BytesIO(src.read_bytes())).convert("RGB"), dtype=np.float32)
    if pano.shape[1] > 4096:  # 출력 640px엔 4k면 충분, 계산 줄이기
        pano = np.asarray(Image.fromarray(pano.astype(np.uint8)).resize((4096, 2048), Image.LANCZOS), dtype=np.float32)
    for k in range(args.views):
        focal = rng.choices(FOCALS, WEIGHTS)[0]
        yaw = k * 360 / args.views + rng.uniform(-10, 10)
        pitch = rng.uniform(-12, 6)  # 매물 사진은 대개 수평이거나 살짝 아래를 본다
        # 3장 중 1장은 세로 사진(매물 사진에 흔함). 라벨은 긴 변 기준이라 세로면 가로 화각 = 짧은 변(24mm) 기준
        portrait = k % 3 == 2
        w, h, sensor = (480, 640, 24.0) if portrait else (640, 480, 36.0)
        img = equirect_to_persp(pano, fov_from_focal_35mm(focal, sensor), yaw, pitch, w=w, h=h)
        dst = out / f"{name}_{k:02d}.jpg"
        save_with_focal(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)), focal, dst)
        rows.append([dst.name, name, f"https://polyhaven.com/a/{name}", ", ".join(info.get("authors", {})),
                     "CC0", focal, round(yaw, 1), round(pitch, 1)])
    print(f"{name}: {args.views}장")

with open(out / "credits.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["file", "pano", "source", "author", "license", "focal_35mm", "yaw", "pitch"])
    w.writerows(rows)
print(f"합계 {len(rows)}장 → {out} (원본 파노라마는 {cache.name}/)")
