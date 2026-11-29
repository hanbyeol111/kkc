"""위키미디어 공용 사진 → 화각 학습 데이터. 실제 카메라로 찍은 실내 사진만 고른다.

라벨 = EXIF FocalLengthIn35mmFilm (우리 0.5x·1x 사진과 같은 방식). 그림·렌더·도면·파노라마는 뺀다.
"""
from pathlib import Path

from PIL import Image

LICENSES = ("CC0", "CC BY", "CC BY-SA", "Public domain")  # 출처 표기만 하면 과제·공개 저장소에 써도 되는 것
# 제목·분류에 이 말이 있으면 사진이 아니거나(그림·렌더·도면) 화각 계산이 안 맞는(파노라마·어안) 파일
NOT_PHOTO = ("painting", "drawing", "watercolo", "akvarell", "illustration", "render", "floor plan", "sketch",
             "engraving", "postcard", "poster", "artwork", "museum object", "scan", "diagram", "model of",
             "panorama", "360°", "360 degree", "fisheye", "fish-eye", "equirectangular", "stitched")


def photo_focal(page: dict) -> float | None:
    """API page(imageinfo·categories 포함) → 실제 사진이면 35mm 환산 초점거리, 아니면 None."""
    info = (page.get("imageinfo") or [{}])[0]
    meta = {m["name"]: m["value"] for m in info.get("metadata") or [] if isinstance(m, dict)}
    lic = info.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
    text = " ".join([page.get("title", "")] + [c["title"] for c in page.get("categories", [])]).lower()
    focal = meta.get("FocalLengthIn35mmFilm")
    ok = (info.get("mime") == "image/jpeg" and meta.get("Make") and meta.get("Model")
          and isinstance(focal, (int, float)) and focal > 0
          and lic.startswith(LICENSES) and not any(w in text for w in NOT_PHOTO))
    try:  # 디지털 줌(0.7x 등)이면 실제 환산 초점거리 = 렌즈 값 × 배율, 0 = 안 씀
        zoom = float(meta.get("DigitalZoomRatio") or 0) or 1.0
    except (TypeError, ValueError):
        zoom = 1.0
    return float(focal) * zoom if ok else None


def save_with_focal(img: Image.Image, focal_35mm: float, path: Path) -> None:
    """썸네일엔 EXIF가 없어서 초점거리를 다시 써 넣는다 → train_fov가 그대로 읽는다."""
    exif = Image.Exif()
    exif.get_ifd(0x8769)[41989] = int(round(focal_35mm))  # FocalLengthIn35mmFilm
    img.convert("RGB").save(path, "JPEG", quality=90, exif=exif)
