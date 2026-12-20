"""Stage the pinned X5 and fold_clothes layout 0 asset subset for native diagnostics."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from urllib.error import HTTPError
from urllib.request import urlopen

from . import CACHE
from .assets import REV, ROOT, fetch, layout


def files_at(folder):
    url = f"https://huggingface.co/api/datasets/RoboDojo-Benchmark/RoboDojo/tree/{REV}/Assets/{folder}?recursive=true"
    for attempt in range(3):
        try:
            result = urlopen(url, timeout=60)
            break
        except HTTPError as exc:
            if exc.code != 429 or attempt == 2:
                raise
            seconds = int(exc.headers.get("retry-after", 60))
            print(f"Rate limited. Retrying in {seconds + 1} s", flush=True)
            time.sleep(seconds + 1)
    with result as response:
        if 'rel="next"' in response.headers.get("Link", ""):
            raise ValueError(f"Unexpectedly large asset tree: {folder}")
        records = json.load(response)
    for item in records:
        if item["type"] == "file":
            path = PurePosixPath(item["path"]).relative_to("Assets")
            if ".." in path.parts or not path.is_relative_to(folder):
                raise ValueError("Invalid asset path")
            yield path, item["size"]


def prepare():
    source = CACHE / "dojo"
    target = source / "Assets"
    if not (source / "scripts/robodojo.sh").is_file():
        raise FileNotFoundError("Prepare the pinned upstream checkout first")
    if (target.is_symlink() or target.exists()) and target.resolve() != ROOT.resolve():
        raise FileExistsError("Existing upstream assets were left unchanged")
    episode = fetch(layout("fold_clothes", 0))
    config = json.loads(episode.read_text())
    paths = ["ASSET_VERSION.json", "Material/Garment/train/Leather020_1K_JPG.usd"]
    folders = [
        "Robots/x5",
        "Object/RoboDojo/Geometry/camera_stand/00000",
        "Object/RoboDojo/Garment/Top_Long/00009",
        "Background",
        "Sensor/Camera",
        "Room/" + config["Room"]["default"],
        "Material/" + config["Table"]["default"],
        "Material/" + config["Ground"]["materials"]["default"],
        "Material/Garment/train/Leather020_1K-JPG",
    ]
    sizes = {}
    for sub in folders:
        files = dict(files_at(sub))
        if not files:
            raise ValueError(f"No files under {sub}")
        sizes.update(files)

    def acquire(rel):
        p = fetch(ROOT / rel)
        if rel in sizes and p.stat().st_size != sizes[rel]:
            raise ValueError(f"Unexpected file size for {rel}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(acquire, [*paths, *sizes]))
    if not target.exists():
        target.symlink_to(ROOT, target_is_directory=True)
    print(
        f"Prepared {len(paths) + len(sizes) + 1} layout-0 inputs. Other tasks may require additional downloads."
    )


if __name__ == "__main__":
    prepare()
