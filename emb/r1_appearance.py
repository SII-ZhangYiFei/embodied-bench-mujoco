"""R1 Pro OBJ visual materials. Only group 1 is rendered, never touch collisions."""

import hashlib
import os
import tempfile
from functools import cache
from xml.etree.ElementTree import SubElement

import numpy as np
from PIL import Image

from . import CACHE

PROFILES = ("hardware", "asset", "legacy")
ATLAS = {"body": "output.jpg", "torso": "output_torso4.jpg"}


def finish(pixels):
    """Replace absolute black and neutral silver swatches, retain UV artwork."""
    rgb = pixels.astype(np.float32)
    neutral = np.ptp(rgb, axis=2) < 12
    dark = neutral & (rgb.max(axis=2) < 20)
    silver = neutral & (rgb.min(axis=2) > 145) & (rgb.max(axis=2) < 190)
    rgb[dark] = [33, 36, 40]
    rgb[silver] += [12, 15, 20]
    return rgb.astype(np.uint8)


@cache
def texture_png(source, profile):
    # Convert the JPEG atlas for the MuJoCo PNG reader. Publish atomically
    # when workers compile different scenes concurrently.
    key = hashlib.sha256(source.read_bytes()).hexdigest()
    path = CACHE / f"r1-v3-{profile}-{key}.png"
    if not path.is_file():
        with Image.open(source) as image:
            rgb = image.convert("RGB")
            if profile == "hardware":
                rgb = Image.fromarray(finish(np.asarray(rgb)))
            with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
                rgb.save(tmp, format="PNG")
            os.replace(tmp.name, path)
    return path


def bind(root, meshes, profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown R1 appearance {profile}")
    asset = root.find("asset")
    if profile != "legacy":
        for part, file in ATLAS.items():
            name = f"r1_{profile}_{part}"
            SubElement(
                asset,
                "texture",
                name=name,
                type="2d",
                file=str(texture_png(meshes / file, profile)),
            )
            SubElement(
                asset,
                "material",
                name=name,
                texture=name,
                rgba="1 1 1 1",
                specular=".18",
                shininess=".4",
            )
    for g in root.find("worldbody").iter("geom"):
        if g.get("group") != "1" or not g.get("mesh"):
            continue
        if profile == "legacy":
            g.set("rgba", ".68 .72 .78 1")
        else:
            g.attrib.pop("rgba", None)
            part = "torso" if g.get("mesh") == "torso_link4" else "body"
            g.set("material", f"r1_{profile}_{part}")
