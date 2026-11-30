"""떠 있는 TensorBoard 화면을 그대로 PNG로 캡처 (Edge 헤드리스). 발표 자료용.

    python scripts/capture_tensorboard.py --out ../텐서보드_캡처              # 한 장
    python scripts/capture_tensorboard.py --out ../텐서보드_캡처 --every 10   # 10분마다 (Ctrl+C로 멈춤)
    python scripts/capture_tensorboard.py --out ../텐서보드_캡처/2차 --runs "scratch|ft"  # 이 실행들만 보이게
"""
import argparse
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def capture(url: str, path: Path, w: int, h: int, runs: str = "") -> None:
    # forceSVG: 헤드리스에선 WebGL 선이 안 그려져서 SVG로 그리게 한다
    subprocess.run([EDGE, "--headless=new", "--hide-scrollbars", f"--window-size={w},{h}", "--virtual-time-budget=15000",
                    f"--user-data-dir={Path(tempfile.gettempdir()) / 'tbcap'}", f"--screenshot={path.resolve()}",
                    f"{url}/?darkMode=false&forceSVG=true&runFilter={quote(runs)}#timeseries"], check=True, capture_output=True)
    if not path.exists():
        raise SystemExit(f"캡처 실패: {url} 에 TensorBoard가 떠 있는지 확인")
    print(f"→ {path}", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:6006")
ap.add_argument("--out", default="tensorboard_png")
ap.add_argument("--size", default="1600x1200", help="가로x세로 픽셀")
ap.add_argument("--runs", default="", help="이 이름(정규식)의 실행만 보이게, 예: \"scratch|ft\"")
ap.add_argument("--every", type=float, default=0, help="N분마다 반복 캡처 (0 = 한 번)")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
w, h = map(int, args.size.split("x"))
while True:
    capture(args.url, out / f"tensorboard_{datetime.now():%m%d_%H%M}.png", w, h, args.runs)
    if not args.every:
        break
    time.sleep(args.every * 60)
