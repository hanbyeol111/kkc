"""매물 사진 화각(°) 추정 + 표준 렌즈(1x) 시야 복원.

- 추정: EfficientNet-B0 전이학습, 출력 1개(수평 화각 회귀).
  데이터: 팀이 같은 위치에서 0.5x·1x로 찍은 실내 사진 쌍. EXIF 35mm 환산 초점거리로 라벨 생성.
- 복원: 직선 투영(rectilinear) 가정 시 가운데 크롭 비율 = tan(θ_std/2) / tan(θ_est/2).
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

STD_FOV_DEG = 69.4  # 35mm 환산 26mm(스마트폰 1x)의 수평 화각
WIDE_FOV_DEG = 85.0  # 이 이상이면 '넓어 보일 수 있음' + 1x로 잘라 보여 줌 (약 0.8x보다 넓은 사진)


def fov_from_focal_35mm(focal_mm: float, sensor_w: float = 36.0) -> float:
    """EXIF FocalLengthIn35mmFilm → 수평 화각(°). 학습 라벨 생성용."""
    return math.degrees(2 * math.atan(sensor_w / (2 * focal_mm)))


def crop_ratio(est_fov_deg: float, std_fov_deg: float = STD_FOV_DEG) -> float:
    # 광각 판정 기준 미만이면 그대로: 모델이 1x 사진을 70~84°로 보는 오차 때문에 멀쩡한 사진을 잘라 '좁은 방'처럼
    # 보이게 하지 않도록. 화면 문구(wide_angle_flag)와 자르기가 같은 기준이라 서로 어긋나지 않는다.
    if est_fov_deg < WIDE_FOV_DEG:
        return 1.0
    return math.tan(math.radians(std_fov_deg) / 2) / math.tan(math.radians(est_fov_deg) / 2)


def restore_standard_view(img: Image.Image, est_fov_deg: float) -> Image.Image:
    """가운데를 잘라 1x로 찍었을 때 보이는 범위만 남긴 뒤 원래 크기로 확대."""
    r = crop_ratio(est_fov_deg)
    w, h = img.size
    cw, ch = w * r, h * r
    box = (round((w - cw) / 2), round((h - ch) / 2), round((w + cw) / 2), round((h + ch) / 2))
    return img.crop(box).resize((w, h), Image.LANCZOS)


def wide_angle_flag(est_fov_deg: float, threshold_deg: float = WIDE_FOV_DEG) -> str:
    """허위 판정이 아니라 참고 정보로만 표시."""
    return "실제보다 넓어 보일 수 있음" if est_fov_deg >= threshold_deg else "표준 화각에 가까움"


def build_model(pretrained: bool = True):
    """EfficientNet-B0 백본 + 회귀 헤드."""
    import torch.nn as nn
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

    m = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.classifier[1].in_features, 1))
    return m


def exif_fov(path) -> float | None:
    """사진 EXIF의 35mm 환산 초점거리 × 디지털 줌 → 화각(°). 없으면 None (학습에서 제외).
    갤럭시 0.6x·0.7x 등은 초광각(13mm)으로 찍고 가운데를 잘라 확대해서 35mm 값은 그대로, DigitalZoomRatio만 바뀐다."""
    ifd = Image.open(path).getexif().get_ifd(0x8769)
    focal = ifd.get(41989)  # FocalLengthIn35mmFilm
    zoom = float(ifd.get(41988) or 0) or 1.0  # DigitalZoomRatio, 0 = 안 씀
    return fov_from_focal_35mm(float(focal) * zoom) if focal else None


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet 정규화
CAMERA_ASPECTS = (4 / 3, 3 / 2, 16 / 9)  # 폰·카메라 원본 비율. 이 밖이면 잘라 낸 사진 → EXIF 화각이 틀림


def standard_aspect(size: tuple[int, int], tol: float = 0.02) -> bool:
    long, short = max(size), min(size)
    return any(abs(long / short - a) <= tol * a for a in CAMERA_ASPECTS)


def _to_tensor(img: Image.Image, size: int = 224):
    """비율을 지켜 긴 변을 size로 줄이고 남는 곳은 평균색(정규화 후 0)으로 채운다.
    가운데 크롭은 화각을 바꾸고, 정사각형으로 찌그러뜨리면 선 기울기(화각 단서)가 바뀌어서 둘 다 안 된다."""
    from torchvision import transforms as T
    img = img.convert("RGB")
    s = size / max(img.size)
    img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), tuple(round(m * 255) for m in MEAN))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return T.Normalize(MEAN, STD)(T.ToTensor()(canvas))


def train_fov(image_dir, epochs: int = 10, lr: float = 1e-4, batch: int = 16,
              out="models/fov.pt", pretrained: bool = True, seed: int = 42, val_from=None):
    """image_dir(폴더 하나 또는 여러 개) 아래 jpg 중 EXIF 초점거리가 있는 사진으로 화각 회귀 학습.
    val_from: 검증 20%를 이 폴더들의 사진에서만 뽑는다. 파노라마에서 만든 사진처럼 같은 방이 여러 장이면
    학습·검증에 같은 방이 섞여 점수가 부풀어서, 검증은 실제 사진으로만 한다. 반환: (model, 검증 MAE[°])."""
    import random
    import statistics

    import torch

    dirs = [image_dir] if isinstance(image_dir, (str, Path)) else image_dir
    data = [(p, f) for d in dirs for p in sorted(Path(d).rglob("*"))
            if p.suffix.lower() in {".jpg", ".jpeg"} and (f := exif_fov(p)) and standard_aspect(Image.open(p).size)]
    if len(data) < 2:
        raise ValueError(f"{image_dir}: EXIF 초점거리 있는 jpg가 2장 미만")
    random.Random(seed).shuffle(data)
    roots = [Path(v).resolve() for v in val_from or []]
    pool = [x for x in data if not roots or any(r in x[0].resolve().parents for r in roots)]
    va = pool[:max(1, len(pool) // 5)]
    tr = [x for x in data if x not in va]
    mid = statistics.median(f for _, f in tr)  # 아무것도 안 배우고 중앙값만 찍을 때와 비교해야 성능을 안다
    print(f"학습 {len(tr)}장 · 검증 {len(va)}장 · 기준선(항상 {mid:.0f}°) MAE {sum(abs(f - mid) for _, f in va) / len(va):.1f}°")

    torch.manual_seed(seed)
    model = build_model(pretrained)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    def batches(rows, flip):
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            imgs = [Image.open(p) for p, _ in chunk]
            if flip:  # 좌우 반전·밝기·색 변형은 화각을 안 바꿈 (파노라마 사진을 실제 폰 사진 쪽으로)
                from torchvision import transforms as T
                jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.03)
                imgs = [jitter(im.convert("RGB").transpose(Image.FLIP_LEFT_RIGHT) if random.random() < 0.5
                               else im.convert("RGB")) for im in imgs]
            yield torch.stack([_to_tensor(im) for im in imgs]), torch.tensor([f for _, f in chunk])

    for _ in range(epochs):
        model.train()
        random.shuffle(tr)
        for x, y in batches(tr, flip=True):
            loss = torch.nn.functional.l1_loss(model(x).squeeze(1) * 100, y)  # 출력 ×100 = 도(°)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        err = [abs(model(x).squeeze(1) * 100 - y) for x, y in batches(va, flip=False)]
    mae = float(torch.cat(err).mean())
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    return model, mae


def load_fov_model(path="models/fov.pt"):
    import torch
    m = build_model(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def predict_fov(model, img: Image.Image) -> float:
    import torch
    model.eval()
    with torch.no_grad():
        return float(model(_to_tensor(img).unsqueeze(0))[0, 0] * 100)
