"""위키미디어 공용(Commons)에서 실제 실내 사진을 받아 화각 학습 데이터로 저장.

    python scripts/fetch_commons_photos.py --dry-run          # 받지 않고 몇 장 모일지만
    python scripts/fetch_commons_photos.py --per-cat 300      # data/raw/photos/commons/ + credits.csv

카메라 EXIF(제조사·모델·35mm 초점거리)가 있는 jpg 중 그림·렌더·도면·파노라마를 뺀 CC 라이선스 사진만.
받은 사진은 1024px 썸네일이고 초점거리를 EXIF로 다시 써 넣어서 train_fov.py에 그대로 넣으면 된다.
CC BY 계열은 출처 표기가 조건이라 credits.csv(작가·라이선스·원본 주소)를 같이 남긴다.
"""
import argparse
import csv
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kkc.vision.commons import photo_focal, save_with_focal  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "kkc-room-fov-student-project/0.1 (university course project)"}
CATS = ["Bedrooms", "Living rooms", "Studio apartments", "Dormitory rooms", "Hotel rooms",
        "Kitchens", "Bathrooms"]


def fetch(url: str) -> bytes:
    """429(너무 잦은 요청)이면 Retry-After만큼(없으면 점점 길게) 기다렸다 다시."""
    for attempt in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 10 * (attempt + 1)
            print(f"  요청이 많다고 해서 {wait}초 쉼")
            time.sleep(wait)


def get(params: dict) -> dict:
    return json.loads(fetch(API + "?" + urllib.parse.urlencode(params)))


def category_pages(cat: str, limit: int) -> list[dict]:
    """분류 안 파일들의 page(imageinfo·categories). 분류 목록이 여러 응답에 나뉘어 와서 pageid로 합친다."""
    params = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": f"Category:{cat}",
              "gcmtype": "file", "gcmlimit": 20, "prop": "imageinfo|categories", "cllimit": "max",
              "iiprop": "url|mime|metadata|extmetadata", "iiextmetadatafilter": "LicenseShortName|Artist",
              "iiurlwidth": 1024}
    pages, cont = {}, {}
    while True:
        r = get(params | cont)
        for pid, p in r.get("query", {}).get("pages", {}).items():
            q = pages.setdefault(pid, {"title": p["title"], "categories": []})
            q["categories"] += p.get("categories", [])
            if "imageinfo" in p:
                q["imageinfo"] = p["imageinfo"]
        if "continue" not in r or len(pages) >= limit:
            return list(pages.values())[:limit]
        cont = r["continue"]
        time.sleep(1)  # 위키미디어 API 예의 (짧으면 429)


def bucket(f: float) -> str:
    return "초광각 ≤16mm(0.5x급)" if f <= 16 else "광각 17~24mm" if f <= 24 else "일반 25~35mm" if f <= 35 else "망원 >35mm"


ap = argparse.ArgumentParser()
ap.add_argument("--per-cat", type=int, default=300, help="분류마다 살펴볼 파일 수")
ap.add_argument("--cats", nargs="+", default=CATS)
ap.add_argument("--out", default=str(ROOT / "data/raw/photos/commons"))
ap.add_argument("--dry-run", action="store_true", help="받지 않고 몇 장 모일지만 출력")
args = ap.parse_args()

out = Path(args.out)
seen, picked = set(), []
for cat in args.cats:
    pages = category_pages(cat, args.per_cat)
    keep = [(p, f) for p in pages if (f := photo_focal(p)) and p["title"] not in seen]
    seen.update(p["title"] for p, _ in keep)
    picked += keep
    print(f"{cat}: 파일 {len(pages)}개 중 실제 사진 {len(keep)}장")
print(f"합계 {len(picked)}장 —", dict(Counter(bucket(f) for _, f in picked)))
if args.dry_run:
    sys.exit()

out.mkdir(parents=True, exist_ok=True)
credits = out / "credits.csv"
new = not credits.exists()
with open(credits, "a", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["file", "title", "source", "artist", "license", "focal_35mm"])
    for p, f in picked:
        info = p["imageinfo"][0]
        dst = out / (re.sub(r"[^\w.-]", "_", p["title"].removeprefix("File:"))[:80].rsplit(".", 1)[0] + ".jpg")
        if dst.exists():
            continue
        try:
            raw = fetch(info["thumburl"])
            save_with_focal(Image.open(io.BytesIO(raw)), f, dst)
        except (OSError, KeyError) as e:  # 받기 실패한 한 장 때문에 전체를 멈추지 않는다
            print(f"건너뜀 {p['title']}: {e}")
            continue
        ext = info.get("extmetadata", {})
        artist = re.sub(r"<[^>]+>", "", ext.get("Artist", {}).get("value", "")).strip()
        w.writerow([dst.name, p["title"], info.get("descriptionurl", ""), artist,
                    ext.get("LicenseShortName", {}).get("value", ""), f])
        time.sleep(0.5)
print(f"저장: {out} (출처 목록 {credits.name})")
