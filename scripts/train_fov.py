"""화각 모델 학습. 사진 폴더(0.5x·1x로 찍은 실내 jpg, EXIF 유지)를 넣으면 models/fov.pt 저장.

    python scripts/train_fov.py data/raw/photos --epochs 10
    python scripts/train_fov.py ../commons_photos ../polyhaven_photos --val-from ../commons_photos --epochs 15
    python scripts/train_fov.py ... --scratch --out ../cv_work/fov_scratch.pt   # 사전 학습 없이 (전이학습과 비교)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kkc.vision.fov import train_fov  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("photos", nargs="+", help="사진 폴더 (여러 개 가능)")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--val-from", nargs="+", help="검증은 이 폴더 사진에서만 (실제 사진 폴더)")
ap.add_argument("--out", default=str(ROOT / "models/fov.pt"))
ap.add_argument("--scratch", action="store_true", help="ImageNet 사전 학습 없이 무작위 가중치에서 시작")
args = ap.parse_args()

_, mae = train_fov(args.photos, epochs=args.epochs, out=args.out, val_from=args.val_from, pretrained=not args.scratch)
print(f"화각 검증 MAE {mae:.1f}°  → {args.out}")
