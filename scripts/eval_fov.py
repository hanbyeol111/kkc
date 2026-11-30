"""화각 모델들을 같은 테스트 사진(EXIF 정답)으로 평가해 나란히 비교.

    python scripts/eval_fov.py models/fov.pt ../cv_work/fov_scratch.pt --photos ../team_scenes
"""
import argparse
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kkc.vision.fov import WIDE_FOV_DEG, crop_ratio, exif_fov, load_fov_model, predict_fov  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--photos", default=str(ROOT.parent / "team_scenes"), help="테스트 사진 폴더 (하위 폴더 포함)")
ap.add_argument("--const", type=float, default=79.0, help="기준선: 항상 이 값만 답할 때")
args = ap.parse_args()

photos = [(p, exif_fov(p)) for p in sorted(Path(args.photos).rglob("*.jpg"))]
photos = [(p, t) for p, t in photos if t]
imgs = [ImageOps.exif_transpose(Image.open(p)) for p, _ in photos]
true = [t for _, t in photos]
print(f"테스트 {len(true)}장 · 기준선(항상 {args.const:.0f}°) MAE {statistics.mean(abs(t - args.const) for t in true):.1f}°")
for path in args.models:
    m = load_fov_model(path)
    pred = [predict_fov(m, im) for im in imgs]
    wide = [t >= WIDE_FOV_DEG for t in true]
    pw = [p >= WIDE_FOV_DEG for p in pred]
    tp = sum(w and q for w, q in zip(wide, pw))
    tn = sum(not w and not q for w, q in zip(wide, pw))
    bias_w = statistics.mean(p - t for p, t, w in zip(pred, true, wide) if w)
    print(f"[{Path(path).name}] MAE {statistics.mean(abs(p - t) for p, t in zip(pred, true)):.1f}° · "
          f"광각 판정 {tp + tn}/{len(true)} (광각 {tp}/{sum(wide)}, 1x {tn}/{len(wide) - sum(wide)}) · "
          f"광각 사진 치우침 {bias_w:+.1f}° · 남기는 범위 오차 "
          f"{statistics.mean(abs(crop_ratio(p) - crop_ratio(t)) for p, t in zip(pred, true)) * 100:.0f}%p", flush=True)
