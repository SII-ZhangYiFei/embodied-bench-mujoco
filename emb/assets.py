"""Fetch only the required official RoboDojo assets, pinned by revision."""

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import CACHE

REV = "7289160159f99f9a65d3dc56921b053e14676326"
ROOT = CACHE / "dojo-assets" / REV
ROBOT = ROOT / "Robots/x5"
ADDED = {
    "pour_by_language": 800,
    "pour_liquid_into_cup": 400,
    "pour_liquid_into_cup_random": 400,
    "imitate_sorting_sequence": 1600,
    "play_tic_tac_toe": 1100,
    "make_kong": 600,
    "fold_clothes": 500,
    "fold_clothes_random": 500,
    "match_and_pick_from_conveyor": 700,
    "pick_from_conveyor_by_image": 700,
    "fasten_screws": 1900,
    "store_laptop_and_headphones": 800,
    "store_laptop_and_headphones_random": 800,
    "make_toast": 1400,
    "make_toast_random": 1400,
    "organize_table": 1000,
    "fill_egg_holder": 700,
    "pack_objects_into_box": 1300,
    "pack_objects_into_box_random": 1300,
    "swap_blocks": 700,
    "press_by_number": 700,
    "store_tools_in_toolbox": 900,
    "play_Xylophone": 500,
    "plug_in_charger": 400,
    "hang_mugs": 800,
    "hang_mugs_random": 800,
    "sweep_blocks": 1000,
    "sweep_blocks_random": 1000,
    "general_pickup": 200,
    "classify_objects": 1100,
    "classify_objects_by_language": 1100,
    "solve_equation": 300,
    "build_tower": 1050,
    "play_stacking_toy": 1200,
    "sort_nesting_dolls_by_size": 1050,
    "sort_nesting_dolls_by_size_random": 1050,
    "pour_balls_into_vase": 600,
    "insert_key": 300,
    "insert_tubes": 500,
    "fill_pen_holder": 1100,
    "deposit_coin": 300,
    "cover_blocks": 800,
    "align_blocks": 200,
    "stack_bowls": 800,
    "stack_bowls_random": 800,
    "put_bottles_into_dustbin": 700,
    "arrange_largest_number": 1050,
    "arrange_largest_number_random": 1050,
}
TASKS = {
    **ADDED,
    "stack_blocks": 550,
    "stack_blocks_by_language": 400,
    "push_T": 600,
    "swap_T": 400,
    "stack_blocks_random": 550,
    "push_T_random": 600,
}


def fetch(path):
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/resolve/{REV}/Assets/{path.relative_to(ROOT)}"
    with (
        tempfile.TemporaryDirectory(dir=path.parent) as folder,
        open(Path(folder) / "asset", "wb") as tmp,
    ):
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "600", url],
            stdout=tmp,
            check=True,
        )
        if path.suffix == ".json":
            json.loads(Path(tmp.name).read_bytes())
        elif path.suffix == ".STL" and tmp.tell() < 1000:
            raise ValueError(path)
        Path(tmp.name).replace(path)
    return path


def layout_count(task):
    return (
        30
        if task.endswith("_random")
        or task in ("arrange_largest_number", "sort_nesting_dolls_by_size", "hang_mugs")
        else 55
    )


def layout(task, episode):
    if task not in TASKS:
        raise KeyError(task)
    if not 0 <= episode < (layout_count(task)):
        raise IndexError(episode)
    return ROOT / "Eval_Layout/RoboDojo/arx_x5/0" / f"{task}_{episode}.json"


def prepare(count):
    paths = [ROBOT / "X5A.urdf", ROBOT / "meshes/base_link.STL"] + [
        ROBOT / f"meshes/link{i}.STL" for i in range(1, 9)
    ]
    from .trajectories import path

    paths.extend(path("imitate_sorting_sequence", i) for i in range(min(count, 55)))
    paths.extend(path("make_kong", i) for i in range(4))
    paths.extend(
        path("play_tic_tac_toe", f"{i}_{j}") for i in range(4) for j in range(9)
    )
    for task in TASKS:
        paths.extend(layout(task, i) for i in range(min(count, layout_count(task))))
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, paths))
    from .dojo_assets import prepare as convert

    convert(ADDED, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1)
    prepare(parser.parse_args().count)
