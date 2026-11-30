"""매물 사진 화각(°) 추정 + 표준 렌즈(1x) 시야 복원.

- 추정: EfficientNet-B0 전이학습, 출력 1개(수평 화각 회귀).
  데이터: 팀이 같은 위치에서 0.5x·1x로 찍은 실내 사진 쌍. EXIF 35mm 환산 초점거리로 라벨 생성.
- 복원: 직선 투영(rectilinear) 가정 시 가운데 크롭 비율 = tan(θ_std/2) / tan(θ_est/2).
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageOps

STD_FOV_DEG = 73.7  # 35mm 환산 24mm(요즘 폰 기본 카메라 1x: 갤럭시 23~24mm, 아이폰 15 이후 24mm)의 수평 화각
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


def zoom_crop(img: Image.Image, focal_35mm: float, target_35mm: float, max_side: int | None = None) -> Image.Image:
    """focal_35mm로 찍은 사진의 가운데를 focal/target만큼 남겨 target_35mm로 찍은 것과 같게 만든다(학습 데이터 증강).
    같은 자리에서 더 좁은 렌즈로 찍은 것과 원근이 같아서 정답 화각을 계산으로 정확히 안다. 더 넓게는 못 만든다."""
    r = focal_35mm / target_35mm
    w, h = img.size
    cw, ch = round(w * r), round(h * r)
    out = img.crop(((w - cw) // 2, (h - ch) // 2, (w - cw) // 2 + cw, (h - ch) // 2 + ch))
    if max_side and max(out.size) > max_side:
        s = max_side / max(out.size)
        out = out.resize((round(out.width * s), round(out.height * s)), Image.LANCZOS)
    return out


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


def exif_fov(src) -> float | None:
    """사진(경로 또는 PIL 이미지) EXIF의 35mm 환산 초점거리 × 디지털 줌 → 화각(°). 없으면 None (학습에서 제외).
    갤럭시 0.6x·0.7x 등은 초광각(13mm)으로 찍고 가운데를 잘라 확대해서 35mm 값은 그대로, DigitalZoomRatio만 바뀐다."""
    img = src if isinstance(src, Image.Image) else Image.open(src)
    ifd = img.getexif().get_ifd(0x8769)
    focal = ifd.get(41989)  # FocalLengthIn35mmFilm
    zoom = float(ifd.get(41988) or 0) or 1.0  # DigitalZoomRatio, 0 = 안 씀
    return fov_from_focal_35mm(float(focal) * zoom) if focal else None


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet 정규화
CAMERA_ASPECTS = (4 / 3, 3 / 2, 16 / 9)  # 폰·카메라 원본 비율. 이 밖이면 잘라 낸 사진 → EXIF 화각이 틀림


def standard_aspect(size: tuple[int, int], tol: float = 0.02) -> bool:
    long, short = max(size), min(size)
    return any(abs(long / short - a) <= tol * a for a in CAMERA_ASPECTS)


def upload_exif_fov(img: Image.Image) -> float | None:
    """올라온 사진의 EXIF 화각. 폰 원본 비율일 때만 믿는다 (잘라 낸 사진은 EXIF 초점거리와 실제 화각이 다름).
    있으면 계산이라 정확하고, None이면 모델로 추정한다. convert() 전 이미지를 넘겨야 EXIF가 남아 있다."""
    return exif_fov(img) if standard_aspect(img.size) else None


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
              out="models/fov.pt", pretrained: bool = True, seed: int = 42, val_from=None, val_dirs=None, init=None):
    """image_dir(폴더 하나 또는 여러 개) 아래 jpg 중 EXIF 초점거리가 있는 사진으로 화각 회귀 학습.
    val_from: 검증 20%를 이 폴더들의 사진에서만 뽑는다. 파노라마에서 만든 사진처럼 같은 방이 여러 장이면
    학습·검증에 같은 방이 섞여 점수가 부풀어서, 검증은 실제 사진으로만 한다.
    val_dirs: 이 폴더 사진 전부를 검증으로만 쓴다 (공간 하나씩 빼는 교차 검증). 반환: (model, 검증 MAE[°]).
    init: 이 모델 파일에서 이어서 학습 (2단계 미세조정: 웹·합성 사진 모델 → 실제 폰 사진).
    학습 오차·에포크별 검증 MAE를 out 옆 runs/<모델 이름>에 TensorBoard 기록으로 남긴다 (tensorboard --logdir <그 폴더>)."""
    import random
    import statistics

    import torch

    def photos(dirs):
        dirs = [dirs] if isinstance(dirs, (str, Path)) else dirs
        return [(p, f) for d in dirs for p in sorted(Path(d).rglob("*"))
                if p.suffix.lower() in {".jpg", ".jpeg"} and (f := exif_fov(p)) and standard_aspect(Image.open(p).size)]

    data = photos(image_dir)
    if len(data) < 2:
        raise ValueError(f"{image_dir}: EXIF 초점거리 있는 jpg가 2장 미만")
    random.Random(seed).shuffle(data)
    if val_dirs:
        va = photos(val_dirs)
        tr = [x for x in data if x not in va]
    else:
        roots = [Path(v).resolve() for v in val_from or []]
        pool = [x for x in data if not roots or any(r in x[0].resolve().parents for r in roots)]
        va = pool[:max(1, len(pool) // 5)]
        tr = [x for x in data if x not in va]
    mid = statistics.median(f for _, f in tr)  # 아무것도 안 배우고 중앙값만 찍을 때와 비교해야 성능을 안다
    print(f"학습 {len(tr)}장 · 검증 {len(va)}장 · 기준선(항상 {mid:.0f}°) MAE {sum(abs(f - mid) for _, f in va) / len(va):.1f}°")

    torch.manual_seed(seed)
    model = build_model(pretrained)
    if init:
        model.load_state_dict(torch.load(init, map_location="cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    def batches(rows, flip):
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            imgs = [ImageOps.exif_transpose(Image.open(p)) for p, _ in chunk]  # 세로로 찍은 폰 사진은 EXIF 회전 반영
            if flip:  # 좌우 반전·밝기·색 변형은 화각을 안 바꿈 (파노라마 사진을 실제 폰 사진 쪽으로)
                from torchvision import transforms as T
                jitter = T.ColorJitter(0.3, 0.3, 0.3, 0.03)
                imgs = [jitter(im.convert("RGB").transpose(Image.FLIP_LEFT_RIGHT) if random.random() < 0.5
                               else im.convert("RGB")) for im in imgs]
            yield torch.stack([_to_tensor(im) for im in imgs]), torch.tensor([f for _, f in chunk])

    def val_mae():
        model.eval()
        with torch.no_grad():
            return float(torch.cat([abs(model(x).squeeze(1) * 100 - y) for x, y in batches(va, flip=False)]).mean())

    from torch.utils.tensorboard import SummaryWriter
    log = SummaryWriter(Path(out).parent / "runs" / Path(out).stem)
    log.add_scalar("검증 MAE(°)/기준선", sum(abs(f - mid) for _, f in va) / len(va), 0)
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(tr)
        for x, y in batches(tr, flip=True):
            loss = torch.nn.functional.l1_loss(model(x).squeeze(1) * 100, y)  # 출력 ×100 = 도(°)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            log.add_scalar("학습 오차(°)/배치", loss.item(), step)
        mae = val_mae()
        log.add_scalar("검증 MAE(°)/에포크", mae, ep)
        log.flush()
        print(f"  에포크 {ep}/{epochs} · 검증 MAE {mae:.1f}°", flush=True)
    log.close()
    if epochs < 1:
        mae = val_mae()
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
