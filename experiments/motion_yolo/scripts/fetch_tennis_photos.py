"""Download the pinned tennis reference photos (Wikimedia Commons) into media/tennis/.

All photos are CC0, public domain, CC BY or CC BY-SA; ATTRIBUTION.md is written
next to them. They are local test input only (media/ is git-ignored).

    uv run python scripts/fetch_tennis_photos.py
"""

from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

PHOTOS = [
    {
        "file": "djokovic-serve.jpg",
        "title": "File:Djokovic serve (27042968785).jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/45/Djokovic_serve_%2827042968785%29.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Djokovic_serve_(27042968785).jpg",
        "license": "CC BY-SA 2.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/2.0",
        "author": "JC"
    },
    {
        "file": "murray-forehand.jpg",
        "title": "File:Andy Murray 2010 Forehand (1).jpg",
        "url": "https://thumb.wikimedia.org/wikipedia/commons/thumb/6/6c/Andy_Murray_2010_Forehand_%281%29.jpg/1280px-Andy_Murray_2010_Forehand_%281%29.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Andy_Murray_2010_Forehand_(1).jpg",
        "license": "CC BY 2.0",
        "license_url": "https://creativecommons.org/licenses/by/2.0",
        "author": "johnwnguyen"
    },
    {
        "file": "nadal-forehand.jpg",
        "title": "File:Rafa Nadal Forehand Wimbledon.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/45/Rafa_Nadal_Forehand_Wimbledon.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Rafa_Nadal_Forehand_Wimbledon.jpg",
        "license": "CC BY 2.0",
        "license_url": "https://creativecommons.org/licenses/by/2.0",
        "author": "Su--May"
    },
    {
        "file": "one-handed-backhand.jpg",
        "title": "File:Single handed backhand.jpg",
        "url": "https://upload.wikimedia.org/wikipedia/commons/9/93/Single_handed_backhand.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Single_handed_backhand.jpg",
        "license": "CC0",
        "license_url": "http://creativecommons.org/publicdomain/zero/1.0/deed.en",
        "author": "Sujays"
    },
    {
        "file": "ostapenko-serve.jpg",
        "title": "File:Jelena Ostapenko serving a ball.jpg",
        "url": "https://thumb.wikimedia.org/wikipedia/commons/thumb/3/36/Jelena_Ostapenko_serving_a_ball.jpg/1280px-Jelena_Ostapenko_serving_a_ball.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Jelena_Ostapenko_serving_a_ball.jpg",
        "license": "CC0",
        "license_url": "http://creativecommons.org/publicdomain/zero/1.0/deed.en",
        "author": "Bonoahx"
    },
    {
        "file": "robredo-serve.jpg",
        "title": "File:Robredo serve (14360599157).jpg",
        "url": "https://thumb.wikimedia.org/wikipedia/commons/thumb/2/29/Robredo_serve_%2814360599157%29.jpg/1280px-Robredo_serve_%2814360599157%29.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Robredo_serve_(14360599157).jpg",
        "license": "CC BY-SA 2.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/2.0",
        "author": "Carine06 from UK"
    },
    {
        "file": "serena-serve.jpg",
        "title": "File:Serena Williams Serve Wimbledon.JPG",
        "url": "https://thumb.wikimedia.org/wikipedia/commons/thumb/5/5f/Serena_Williams_Serve_Wimbledon.JPG/1280px-Serena_Williams_Serve_Wimbledon.JPG",
        "page": "https://commons.wikimedia.org/wiki/File:Serena_Williams_Serve_Wimbledon.JPG",
        "license": "Public domain",
        "license_url": None,
        "author": "Clavecin"
    }
]

USER_AGENT = "motion-yolo-bench/0.1 (local test-data script)"


def fetch(url: str, attempts: int = 6) -> bytes:
    """GET with backoff: Wikimedia answers bursts with HTTP 429."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == attempts - 1:
                raise
            wait = float(error.headers.get("Retry-After") or 10 * (attempt + 1))
            print(f"  rate limited, retrying in {wait:.0f} s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def main(target: str = "media/tennis") -> int:
    out = Path(target)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Tennis reference photos", "",
             "Downloaded from Wikimedia Commons (1280 px thumbnails where available). Local test input only.", ""]
    for photo in PHOTOS:
        path = out / photo["file"]
        if not path.exists():
            path.write_bytes(fetch(photo["url"]))
            time.sleep(3.0)   # be polite to the Wikimedia servers
        print(f"{path}  {path.stat().st_size // 1024} KB")
        license_text = photo["license"] + (f" ({photo['license_url']})" if photo.get("license_url") else "")
        lines.append(f"- `{photo['file']}`: [{photo['title']}]({photo['page']}), by {photo['author'] or 'unknown'}, "
                     f"{license_text}. Cropped and resized by motion-yolo at run time.")
    (out / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
