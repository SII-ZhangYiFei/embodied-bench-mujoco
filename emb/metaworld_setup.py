"""Install only Farama Meta-World's pinned Python package and assets locally."""

import hashlib
import subprocess
import tempfile
import zipfile
from pathlib import Path

from . import CACHE

VERSION = "3.1.2"
PACKAGE = f"metaworld-{VERSION}-py3-none-any.whl"
URL = f"https://files.pythonhosted.org/packages/94/b3/a1928724e243a9fcaa3413f0e2af908a3ded5bd7ba6d042d9da96b3f1e3c/{PACKAGE}"
SHA256 = "57bf9ab7e1360777b0f853dafde29d3b39c7e002ee678c125df924be016c3a3a"
RUNTIME = CACHE / "meta-pkgs" / VERSION


def install():
    target = RUNTIME / "metaworld" / "__init__.py"
    if target.is_file():
        return
    RUNTIME.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNTIME.parent) as folder:
        wheel = Path(folder) / PACKAGE
        subprocess.run(["curl", "-fsSL", "--retry", "3", URL, "-o", wheel], check=True)
        with wheel.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise ValueError("Meta-World wheel checksum mismatch")
        staged = Path(folder) / "site"
        with zipfile.ZipFile(wheel) as package:
            package.extractall(staged)
        staged.rename(RUNTIME)


if __name__ == "__main__":
    install()
    print(
        f"Installed Meta-World {VERSION}. Run ./run physics.metaworld to check the scripted policies."
    )
