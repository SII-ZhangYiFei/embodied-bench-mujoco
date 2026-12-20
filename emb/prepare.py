"""Build private runtime copies. Never edit the installed packages or source checkout."""

import shutil
import subprocess
import tempfile
from importlib.metadata import distribution
from pathlib import Path

from . import CACHE

REV = "8f1084e3132a39270c3a13ebe37270a43ece2a01"


def edit(path, old, new):
    text = path.read_text()
    if old not in text:
        raise ValueError(f"unexpected upstream code in {path}: {old}")
    path.write_text(text.replace(old, new))


def prepare():
    repo = CACHE / "libero"
    CACHE.mkdir(exist_ok=True)
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "https://github.com/Lifelong-Robot-Learning/LIBERO.git",
                repo,
            ],
            check=True,
        )
    pkg = distribution("robosuite")
    if pkg.version != "1.4.1":
        raise ValueError("expected robosuite 1.4.1")
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        root = Path(tmp)
        with tempfile.TemporaryFile() as archive:
            subprocess.run(
                ["git", "-C", repo, "archive", REV, "libero/libero"],
                stdout=archive,
                check=True,
            )
            archive.seek(0)
            subprocess.run(["tar", "xf", "-", "-C", root], stdin=archive, check=True)
        lib = root / "libero/libero"
        (root / "libero/__init__.py").touch()
        init = lib / "__init__.py"
        init.write_text(
            init.read_text().split("def get_libero_path")[0]
            + "def get_libero_path(key):\n    return get_default_path_dict()[key]\n"
        )
        edit(
            lib / "envs/__init__.py",
            "from .venv import SubprocVectorEnv, DummyVectorEnv",
            "",
        )
        edit(lib / "envs/env_wrapper.py", "import matplotlib.cm as cm", "")
        edit(
            lib / "envs/env_wrapper.py",
            "        seg_im = np.mod",
            "        import matplotlib.cm as cm\n        seg_im = np.mod",
        )
        edit(
            lib / "benchmark/__init__.py",
            "import torch",
            "from emb.libero import load_states",
        )
        edit(lib / "benchmark/__init__.py", "torch.load(", "load_states(")
        rs = root / "robosuite"
        shutil.copytree(
            pkg.locate_file("robosuite"),
            rs,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        edit(
            rs / "controllers/base_controller.py",
            "mass_matrix, self.sim.data.qM",
            "self.sim.data._data, mass_matrix",
        )
        edit(
            rs / "utils/binding_utils.py",
            "joint_type = self.jnt_type[joint_id]",
            "joint_type = int(self.jnt_type[joint_id])",
        )
        (rs / "macros_private.py").write_text("MUJOCO_GPU_RENDERING = False\n")
        dst = CACHE / "runtime"
        if dst.exists():
            shutil.rmtree(dst)
        root.rename(dst)


if __name__ == "__main__":
    prepare()
