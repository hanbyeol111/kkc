"""팀 사진 공간 단위 교차 검증 + 잘라 내기 증강 (위키미디어·Poly Haven과 함께 학습).

    python scripts/cv_team.py ../team_scenes --extra ../commons_photos ../polyhaven_photos --folds dorm_room office lounge
    python scripts/cv_team.py ../team_scenes --extra ../commons_photos ../polyhaven_photos --folds --final

team_scenes/<공간>/*.jpg (EXIF 원본). 회차마다 한 공간을 통째로 검증으로 빼고(같은 방이 학습에 섞이면 점수가 부풀어서),
나머지 공간 사진은 가운데를 잘라 더 좁은 배율 사진으로 늘려(정답은 계산으로 정확) 학습한다.
--final: 모든 공간으로 학습해 models/fov.pt (앱이 쓰는 모델). 평가 숫자는 교차 검증 회차들의 평균을 쓴다.

2단계 미세조정 (웹·합성 사진으로 학습한 앱 모델 → 팀 실제 사진만으로 이어서 학습, 회차마다 전/후 비교):
    python scripts/cv_team.py ../team_scenes --init models/fov.pt --epochs 5 --lr 3e-5
--eval-only: 학습 없이 저장된 회차 모델(fov_without_<공간>.pt)을 지금 라벨로 다시 평가.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kkc.vision.commons import save_with_focal  # noqa: E402
from kkc.vision.fov import WIDE_FOV_DEG, crop_ratio, exif_fov, load_fov_model, predict_fov, train_fov, zoom_crop  # noqa: E402

TARGETS = [14, 15, 16, 18, 20, 22, 24, 26, 28, 32]  # 잘라 낼 목표 35mm 환산 초점거리 (정수라 EXIF 정답이 정확)


def focal_35mm(path) -> float:
    ifd = Image.open(path).getexif().get_ifd(0x8769)
    return float(ifd[41989]) * (float(ifd.get(41988) or 0) or 1.0)  # 디지털 줌 반영


def augment(scene_dirs, out: Path) -> int:
    """원본(똑바로 세워 1024px) + 더 좁은 배율로 자른 사진들을 out에 저장."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):  # 라벨을 고친 뒤 다시 만들 때 예전 정답의 사진이 섞이지 않게
        old.unlink()
    n = 0
    for d in scene_dirs:
        for p in sorted(Path(d).glob("*.jpg")):
            f = focal_35mm(p)
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            for t in [f] + [t for t in TARGETS if t >= f * 1.08]:
                save_with_focal(zoom_crop(img, f, t, max_side=1024), t, out / f"{Path(d).name}_{p.stem}_{round(t)}mm.jpg")
                n += 1
    return n


def evaluate(model, scene_dir) -> list[dict]:
    rows = []
    for p in sorted(Path(scene_dir).glob("*.jpg")):
        true = exif_fov(p)
        pred = predict_fov(model, ImageOps.exif_transpose(Image.open(p)))
        rows.append({"scene": Path(scene_dir).name, "file": p.name, "true": round(true, 1), "pred": round(pred, 1)})
    return rows


def report(rows, title):
    err = [abs(r["pred"] - r["true"]) for r in rows]
    judge = sum((r["true"] >= WIDE_FOV_DEG) == (r["pred"] >= WIDE_FOV_DEG) for r in rows)
    crop = [abs(crop_ratio(r["pred"]) - crop_ratio(r["true"])) for r in rows]
    print(f"[{title}] {len(rows)}장 · MAE {statistics.mean(err):.1f}° · 광각 판정 {judge}/{len(rows)} "
          f"· 남기는 범위 오차 평균 {statistics.mean(crop) * 100:.0f}%p", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("scenes", help="공간별 폴더가 든 폴더 (예: ../team_scenes)")
ap.add_argument("--extra", nargs="*", default=[], help="함께 학습할 사진 폴더 (위키미디어·Poly Haven)")
ap.add_argument("--folds", nargs="*", default=None, help="검증으로 뺄 공간 이름들 (기본: 전부)")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--work", default=str(ROOT.parent / "cv_work"), help="증강 사진·회차 모델 저장 (저장소 밖)")
ap.add_argument("--final", action="store_true", help="모든 공간으로 학습해 models/fov.pt 저장")
ap.add_argument("--init", help="이 모델에서 이어서 학습 (2단계 미세조정). 회차마다 학습 전 성적도 같이 낸다")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--eval-only", action="store_true", help="학습 없이 저장된 회차 모델을 다시 평가")
args = ap.parse_args()

scenes = sorted(d for d in Path(args.scenes).iterdir() if d.is_dir())
work = Path(args.work)
folds = [d for d in scenes if args.folds is None or d.name in args.folds]
tag = "fov_ft" if args.init else "fov"  # 미세조정 모델은 이름을 달리해 이전 회차 모델을 덮어쓰지 않는다
all_rows, before_rows = [], []
for val in folds:
    out = work / f"{tag}_without_{val.name}.pt"
    if args.eval_only:
        model = load_fov_model(out)
    else:
        aug = work / f"aug_without_{val.name}"
        n = augment([d for d in scenes if d != val], aug)
        print(f"== 검증: {val.name} · 학습 공간 사진 증강 {n}장", flush=True)
        model, _ = train_fov([aug, *args.extra], epochs=args.epochs, lr=args.lr, out=out, val_dirs=[val], init=args.init)
    if args.init:
        rows = evaluate(load_fov_model(args.init), val)
        report(rows, f"{val.name} 검증 · 추가 학습 전")
        before_rows += rows
    rows = evaluate(model, val)
    report(rows, f"{val.name} 검증" + (" · 추가 학습 후" if args.init else ""))
    all_rows += rows
if all_rows:
    with open(work / f"cv_results{'_ft' if args.init else ''}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    if before_rows:
        report(before_rows, "교차 검증 전체 · 추가 학습 전")
    report(all_rows, "교차 검증 전체" + (" · 추가 학습 후" if args.init else ""))
if args.final:
    aug = work / "aug_all"
    n = augment(scenes, aug)
    print(f"== 최종 모델: 모든 공간 증강 {n}장", flush=True)
    train_fov([aug, *args.extra], epochs=args.epochs, lr=args.lr, out=ROOT / "models/fov.pt", val_from=[aug], init=args.init)
    print("→ models/fov.pt", flush=True)
