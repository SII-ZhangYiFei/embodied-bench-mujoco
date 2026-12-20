"""Stage clean source from two local git checkouts with user-provided assets."""

import argparse
import shutil
import subprocess
from pathlib import Path

from . import CACHE
from .prepare import edit

REVS = {
    "robocasa": "0eae0634a61ad2be33962c9de7000a2dd1ee573f",
    "robosuite": "aaa8b9b214ce8e77e82926d677b4d61d55e577ab",
}


def prepare(casa, suite):
    root = CACHE / "runtime-casa"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    for name, repo in [("robocasa", casa), ("robosuite", suite)]:
        with subprocess.Popen(
            [
                "git",
                "-C",
                repo,
                "archive",
                REVS[name],
                name,
                ":(exclude)" + name + "/models/assets",
            ],
            stdout=subprocess.PIPE,
        ) as cmd:
            subprocess.run(["tar", "xf", "-", "-C", root], stdin=cmd.stdout, check=True)
            if cmd.wait():
                raise ValueError(repo)
        assets = repo.resolve() / name / "models/assets"
        if not assets.is_dir():
            raise FileNotFoundError(assets)
        (root / name / "models/assets").symlink_to(assets)
    edit(root / "robocasa/__init__.py", "3.2.6", "4.2.0")
    edit(root / "robocasa/__init__.py", "1.23.2", "2.2.6")
    rs = root / "robosuite"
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("robocasa", type=Path)
    p.add_argument("robosuite", type=Path)
    a = p.parse_args()
    prepare(a.robocasa, a.robosuite)
