"""Download freely-licensed oil-sheen / oil-slick / algal-bloom photos from Wikimedia Commons.

The images land in data/oil_algae/real/images/ together with a credits.csv (title, author,
licence, source URL) for the report. Label them afterwards with scripts/label_masks.py.

    python scripts/fetch_oil_algae_images.py --per-query 15
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import requests

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "water-pollution-cv/1.0 (student machine-vision project)"}
CATEGORIES = {
    "oil": ["Category:Oil sheen", "Category:Oil spills"],
    "algae": ["Category:Algal blooms"],
}


def api_get(params: dict, retries: int = 5) -> dict:
    for attempt in range(retries):
        r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 10 * (attempt + 1)))
            print(f"rate limited, waiting {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    return {}


def category_files(category: str, limit: int) -> list[dict]:
    params = {
        "action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": category,
        "gcmtype": "file", "gcmlimit": limit,
        "prop": "imageinfo", "iiprop": "url|extmetadata|mime", "iiurlwidth": 1280,
    }
    pages = api_get(params).get("query", {}).get("pages", {})
    return [p for p in pages.values() if p.get("imageinfo")]


def clean(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/oil_algae/real/images")
    ap.add_argument("--per-query", type=int, default=12)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    credits_path = out.parent / "credits.csv"
    seen = set()
    rows = []
    for kind, categories in CATEGORIES.items():
        for cat in categories:
            try:
                pages = category_files(cat, args.per_query)
            except Exception as e:  # network hiccups should not kill the whole run
                print("query failed:", cat, e)
                continue
            print(f"{cat}: {len(pages)} files")
            time.sleep(1.0)
            for p in pages:
                info = p["imageinfo"][0]
                if info.get("mime") not in ("image/jpeg", "image/png") or p["title"] in seen:
                    continue
                seen.add(p["title"])
                url = info.get("thumburl") or info["url"]
                name = f"{kind}_{len([r for r in rows if r['kind'] == kind]):03d}.jpg"
                try:
                    data = requests.get(url, headers=HEADERS, timeout=60).content
                except Exception as e:
                    print("download failed:", url, e)
                    continue
                (out / name).write_bytes(data)
                meta = info.get("extmetadata", {})
                rows.append({"file": name, "kind": kind, "title": p["title"],
                             "author": clean(meta.get("Artist", {}).get("value", "")),
                             "license": meta.get("LicenseShortName", {}).get("value", ""),
                             "source": info.get("descriptionurl", "")})
                print(f"{name}  <- {p['title']}")
                time.sleep(1.0)
    with credits_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "kind", "title", "author", "license", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {len(rows)} images to {out} (credits: {credits_path})")


if __name__ == "__main__":
    main()
