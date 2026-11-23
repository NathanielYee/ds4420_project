"""code to download source data into csvs"""

import csv
import json
import shutil
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"


def download_file(url, path):
    if not path.exists():
        request = Request(url, headers={"User-Agent": "DS4420 student research"})
        temp = path.with_suffix(".tmp")
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response, temp.open("wb") as output:
                    shutil.copyfileobj(response, output)
                temp.replace(path)
                break
            except (HTTPError, URLError, TimeoutError):
                temp.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2)


def cached_json(url, path):
    download_file(url, path)
    return json.loads(path.read_text())


def save_csv(path, rows, fields):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


