"""RoboDojo entry points. Native delegates to the upstream CLI without MuJoCo."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import CACHE

UPSTREAM = "d419d611ff7c5541be986c43e63420fa70e792c8"


def native(*args, root=CACHE / "dojo"):
    """Forward upstream arguments unchanged and return the simulator CLI exit code."""
    root = Path(root).resolve()
    if not (root / ".git").exists():
        raise FileNotFoundError(
            f"Missing RoboDojo checkout at {root}. See docs/validation.md"
        )
    git = ["git", "-C", str(root)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if (
        revision != UPSTREAM
        or subprocess.run(
            [*git, "diff", "--quiet", "HEAD", "--"], check=False
        ).returncode
    ):
        raise RuntimeError(f"Expected unmodified RoboDojo sources at {UPSTREAM}")
    return subprocess.run(
        ["bash", "scripts/robodojo.sh", *(args or ("--help",))], cwd=root, check=False
    ).returncode


def mapped(task, *, mass="layout", hardware_control=False):
    """Create the explicitly approximate MuJoCo environment, without an Isaac fallback."""
    from .mapped_dojo import MappedDojo

    return MappedDojo(task, mass=mass, hardware_control=hardware_control)


def main(argv):
    if argv[:1] == ["native"]:
        return native(*argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use python3 -m emb.original native --help for the original RoboDojo commands.",
    )
    parser.add_argument("mode", choices=["mapped", "native"])
    parser.add_argument("task")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument(
        "--mass",
        choices=("layout", "isaac"),
        default="layout",
        help="isaac replays the anomalous measured garment mass for fold_clothes layout 0 only",
    )
    parser.add_argument("--hardware-control", action="store_true")
    args = parser.parse_args(argv)
    with mapped(
        args.task, mass=args.mass, hardware_control=args.hardware_control
    ) as env:
        env.reset(args.episode)
        print(json.dumps(env.mapping_report(), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
