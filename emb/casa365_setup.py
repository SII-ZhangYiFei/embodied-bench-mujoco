"""Stage the pinned RoboCasa365 release without touching the older runtime or checkout."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import CACHE
from .prepare import edit

ARCHIVE = "https://codeload.github.com/robocasa/robocasa/tar.gz/refs/tags/v1.0"
DIGEST = "2627c8660cdd0df115f59c9fef30c79cfccec1d5839263f84ec4671d005a488e"
ROOT = CACHE / "casa365"
ASSETS = ROOT / "assets"
RUNTIME = ROOT / "runtime"
RELEASES = {
    "robocasa/robocasa-assets": "1b92c3d02ca4354984fec961357db0bff7b32166",
    "nvidia/PhysicalAI-Kitchen-Assets": "420a04af939c34873e6839a586b70844baf28aab",
}


def fetch(url, path, digest):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.is_file():
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "-C", "-", url, "-o", tmp], check=True
        )
    else:
        tmp = path
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch in {tmp}")
    tmp.replace(path)
    return path


def assets():
    for repo, folder, out in (
        ("robocasa/robocasa-assets", "", ""),
        ("nvidia/PhysicalAI-Kitchen-Assets", "fixtures_lightwheel", "fixtures"),
        (
            "nvidia/PhysicalAI-Kitchen-Assets",
            "objects_lightwheel",
            "objects/lightwheel",
        ),
    ):
        rev = RELEASES[repo]
        url = f"https://huggingface.co/api/datasets/{repo}/tree/{rev}"
        if folder:
            url += "/" + folder
        for item in json.loads(
            subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
        ):
            path = item["path"]
            if not path.endswith(".zip"):
                continue
            if not folder and path not in (
                "textures.zip",
                "aigen_objs.zip",
                "generative_textures.zip",
                "objaverse.zip",
            ):
                continue
            destination = (
                out
                if folder or path in ("textures.zip", "generative_textures.zip")
                else "objects"
            )
            yield (
                f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}",
                ROOT / path,
                item["lfs"]["oid"],
                ASSETS / destination,
            )


def unpack(job):
    url, path, digest, destination = job
    archive = fetch(url, path, digest)
    with zipfile.ZipFile(archive) as z:
        z.extractall(destination)


def overlay(source, destination):
    for folder in source.iterdir():
        if folder.name.startswith("__"):
            continue
        dest = destination / folder.name
        if dest.is_dir() and folder.is_dir():
            overlay(folder, dest)
        elif not dest.exists():
            dest.symlink_to(folder)


def install_suite(src, root):
    """Use a pinned local robosuite checkout when no RoboCasa 0.2 runtime exists."""
    from .prepare_casa import REVS

    assets = src.resolve() / "robosuite/models/assets"
    if not assets.is_dir():
        raise FileNotFoundError(assets)
    with subprocess.Popen(
        [
            "git",
            "-C",
            src,
            "archive",
            REVS["robosuite"],
            "robosuite",
            ":(exclude)robosuite/models/assets",
        ],
        stdout=subprocess.PIPE,
    ) as cmd:
        subprocess.run(["tar", "xf", "-", "-C", root], stdin=cmd.stdout, check=True)
        if cmd.wait():
            raise ValueError(src)
    rs = root / "robosuite"
    (rs / "models/assets").symlink_to(assets)
    edit(
        rs / "utils/binding_utils.py",
        "model = mujoco.MjModel.from_xml_string(xml)",
        "from emb.casa import compile_kitchen\n        model = compile_kitchen(xml)",
    )
    edit(
        rs / "controllers/parts/controller.py",
        "mass_matrix, self.sim.data.qM",
        "self.sim.data._data, mass_matrix",
    )
    edit(
        rs / "utils/binding_utils.py",
        "joint_type = self.jnt_type[joint_id]",
        "joint_type = int(self.jnt_type[joint_id])",
    )
    (rs / "macros_private.py").write_text("MUJOCO_GPU_RENDERING = False\n")


def stage(src=None):
    suite = CACHE / "runtime-casa/robosuite"
    if src is None and not suite.is_dir():
        raise FileNotFoundError("Run emb.prepare_casa first to stage robosuite 1.5.2")
    archive = fetch(ARCHIVE, ROOT / "v1.tar.gz", DIGEST)
    if RUNTIME.is_dir():
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        with tarfile.open(archive) as t:
            t.extractall(
                tmp,
                members=[i for i in t if i.name.startswith("robocasa-1.0/robocasa/")],
                filter="data",
            )
        root = Path(tmp) / "robocasa-1.0"
        if src is None:
            (root / "robosuite").symlink_to(suite.resolve())
        else:
            install_suite(src, root)
        rc = root / "robocasa"
        edit(rc / "__init__.py", "3.3.1", "4.2.0")
        edit(rc / "__init__.py", "2.2.5", "2.2.6")
        edit(
            rc / "__init__.py",
            "from robocasa.wrappers.gym_wrapper import RoboCasaGymEnv",
            "",
        )
        edit(rc / "utils/env_utils.py", "import gymnasium as gym", "")
        edit(
            rc / "utils/env_utils.py",
            "    assert isinstance(env, gym.Env)",
            "    import gymnasium as gym\n    assert isinstance(env, gym.Env)",
        )
        dest = rc / "models/assets"
        for name in ("textures", "objects", "generative_textures"):
            (dest / name).symlink_to(ASSETS / name)
        overlay(ASSETS / "fixtures", dest / "fixtures")
        root.rename(RUNTIME)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--robosuite",
        type=Path,
        help="Pinned local robosuite checkout, optional if v0.2 is staged",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--reuse",
        action="store_true",
        help="Use already extracted assets in .cache/casa365/assets",
    )
    args = p.parse_args()
    required = (
        "objects/objaverse",
        "objects/aigen_objs",
        "objects/lightwheel",
        "fixtures/cabinets",
        "textures",
        "generative_textures/wall",
    )
    if (
        RUNTIME.exists()
        and all((RUNTIME / "robocasa/models/assets" / k).is_dir() for k in required)
        and (RUNTIME / "robosuite").is_dir()
    ):
        return
    if args.robosuite is None and not (CACHE / "runtime-casa/robosuite").is_dir():
        p.error("pass --robosuite /path/to/robosuite")
    if not args.reuse:
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(unpack, assets()))
    missing = [k for k in required if not (ASSETS / k).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing asset groups: {missing}")
    stage(args.robosuite)
    if not (RUNTIME / "robosuite").is_dir():
        raise FileNotFoundError("The staged robosuite checkout is unavailable")


if __name__ == "__main__":
    main()
