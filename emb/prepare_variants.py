"""Stage isolated upstream dependencies. Source repos and data stay in .cache."""

import argparse
import hashlib
import re
import shutil
import subprocess
import zipfile

import yaml

from . import CACHE
from .variants import mapping

SOURCES = {
    "pro": (
        "https://github.com/Zxy-MLlab/LIBERO-PRO",
        "eafdb809426b13153aa1e4c42d6601844217dfec",
    ),
    "prodata": (
        "https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro",
        "c86fc3b8293185a6f373677018ff3e37f8391602",
    ),
    "plus": (
        "https://github.com/sylvestf/LIBERO-plus",
        "4976dc30028e805ff8094b55501d532c48fec182",
    ),
}
URL = "https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/dd2bd61b7d9a6fef1abc52d606e983b41886a149/assets.zip"
DIGEST = "96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf"


def checkout(name):
    folder = CACHE / name
    url, rev = SOURCES[name]
    if not folder.exists():
        subprocess.run(["git", "init", folder], check=True)
        subprocess.run(
            ["git", "-C", folder, "fetch", "--depth=1", url, rev], check=True
        )
        subprocess.run(["git", "-C", folder, "checkout", "--detach", rev], check=True)
    if subprocess.check_output(
        ["git", "-C", folder, "rev-parse", "HEAD"], text=True
    ).strip() != rev or subprocess.call(
        ["git", "-C", folder, "diff", "--quiet", "HEAD"]
    ):
        raise ValueError(f"Expected clean {rev} in {folder}")
    return folder


def plus_assets():
    folder = CACHE / "large"
    folder.mkdir(exist_ok=True)
    z = folder / "assets.zip"
    if not z.exists():
        subprocess.run(["curl", "-fL", "--retry", "5", "-o", z, URL], check=True)
    with z.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Invalid Plus assets archive")
    target = folder / "plus-data"
    if not (target / ".complete").is_file():
        with zipfile.ZipFile(z) as archive:
            archive.extractall(target)
        (target / ".complete").touch()
    return next(p for p in target.rglob("assets") if (p / "scenes").is_dir())


def generate_env(repo, root):
    cfg = yaml.safe_load((repo / "libero_ood/ood_environment.yaml").read_text())
    for suite, names in mapping(root).items():
        if not suite.endswith("_env"):
            continue
        dest = root / "bddl_files" / suite
        dest.mkdir()
        base = suite[:-4]
        for n in names:
            text = (
                CACHE / "runtime/libero/libero/bddl_files" / base / (n + ".bddl")
            ).read_text()
            source = cfg[base][n][0]
            text = text.replace(source, "living_room_table")
            text = re.sub(
                r"\(problem\s+LIBERO_\w+\)",
                "(problem LIBERO_Living_Room_Tabletop_Manipulation)",
                text,
                count=1,
            )
            text = re.sub(
                r"(?m)^(\s*living_room_table\s+-\s*)\w+",
                r"\1living_room_table",
                text,
                count=1,
            )
            (dest / (n + ".bddl")).write_text(text)


def patch_domain(root):
    p = root / "envs/bddl_base_domain.py"
    s = p.read_text().replace(
        "class BDDLBaseDomain(SingleArmEnv):",
        """class BDDLBaseDomain(SingleArmEnv):
    def _initialize_sim(self, xml_string=None):
        from emb.pro import transform
        super()._initialize_sim(transform(xml_string or self.model.get_xml(),self.bddl_file_name))
""",
    )
    p.write_text(s)
    p = root / "envs/bddl_utils.py"
    p.write_text(
        p.read_text().replace(
            'print("%s is not recognized in problem" % t)',
            'if t != ":perturbation_config": print("%s is not recognized in problem" % t)',
        )
    )


def prepare(family):
    repo = checkout(family)
    src = repo / "libero/libero"
    data = src if family == "plus" else checkout("prodata")
    assets = plus_assets() if family == "plus" else src / "assets"
    if not assets.is_dir():
        raise FileNotFoundError(assets)
    dst = CACHE / ("runtime-" + family)
    if dst.exists():
        shutil.rmtree(dst)
    root = dst / "libero/libero"
    root.mkdir(parents=True)
    (root.parent / "__init__.py").touch()
    (root / "__init__.py").write_text(
        (src / "__init__.py").read_text().split("def get_libero_path")[0]
        + "def get_libero_path(key):\n    return get_default_path_dict()[key]\n"
    )
    for d in ["envs", "utils", "benchmark"]:
        shutil.copytree(src / d, root / d)
    (root / "assets").symlink_to(assets)
    (root / "init_files").symlink_to(data / "init_files")
    shutil.copytree(data / "bddl_files", root / "bddl_files")
    if family == "pro":
        generate_env(repo, root)
        patch_domain(root)
    init = root / "envs/__init__.py"
    init.write_text(
        init.read_text().replace(
            "from .venv import SubprocVectorEnv, DummyVectorEnv", ""
        )
    )
    wrapper = root / "envs/env_wrapper.py"
    s = (
        wrapper.read_text()
        .replace("import matplotlib.cm as cm", "")
        .replace(
            "        seg_im = np.mod",
            "        import matplotlib.cm as cm\n        seg_im = np.mod",
        )
        .replace("np.float_", "np.float64")
        .replace("np.fromstring(", "np.frombuffer(")
    )
    s = s.replace(
        "plasma_fractal(wibbledecay=",
        "plasma_fractal(mapsize=max(256,1<<(max(height_x,weight_x)-1).bit_length()),wibbledecay=",
    )
    wrapper.write_text(s.replace("if x.shape != (224, 224):", "if x.ndim == 3:"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=["pro", "plus"])
    prepare(p.parse_args().family)
