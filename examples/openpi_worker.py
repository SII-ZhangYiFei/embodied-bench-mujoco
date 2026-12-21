"""Local OpenPI JAX inference for LIBERO, using the pinned public checkpoint files."""

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MANIFEST = (
    Path(__file__).resolve().parents[1] / "docs/physics/revision/openpi-files.json"
)
MODELS = ("pi0_libero", "pi05_libero")


def verify(model, root):
    manifest = json.loads(MANIFEST.read_text())
    for name, expected in manifest[model].items():
        path = root / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected {model} checkpoint file {name}")
    if (root / "model.safetensors").exists():
        raise ValueError("Expected an Orbax checkpoint without PyTorch weights")


def observation(packet, tools):
    if set(packet) != {
        "agentview",
        "robot0_eye_in_hand",
        "instruction",
        "proprio",
        "reset",
        "seed",
    }:
        raise ValueError("Use the rgb_proprio observation track")

    def image(name):
        a = packet[name]
        if a.shape != (256, 256, 3) or a.dtype != np.uint8:
            raise ValueError("Expected 256px upright RGB")
        # The renderer already flips native OpenGL rows. Complete the 180-degree
        # rotation used in OpenPI's LIBERO client by reversing the columns.
        return tools.convert_to_uint8(
            tools.resize_with_pad(np.ascontiguousarray(a[:, ::-1]), 224, 224)
        )

    x = packet["proprio"]
    if x.shape != (8,) or not np.isfinite(x).all():
        raise ValueError("Invalid end-effector state")
    return {
        "observation/image": image("agentview"),
        "observation/wrist_image": image("robot0_eye_in_hand"),
        "observation/state": x.copy(),
        "prompt": str(packet["instruction"]),
    }


def load_policy(model, root):
    verify(model, root)
    import jax
    from openpi.policies import policy_config
    from openpi.shared import download
    from openpi.training import config

    tokenizer = download.maybe_download(
        "gs://big_vision/paligemma_tokenizer.model", gs={"token": "anon"}
    )
    if (
        hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        != "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
    ):
        raise ValueError("Unexpected PaliGemma tokenizer")
    print(model, jax.devices(), file=sys.stderr, flush=True)
    policy = policy_config.create_trained_policy(
        config.get_config(model), root.resolve()
    )
    return policy


def serve(model, root, out, *, warmup=False):
    import jax

    if __package__:
        from .smolvla_worker import request
    else:
        from smolvla_worker import request
    from openpi_client import image_tools

    policy = load_policy(model, root)
    if warmup:
        rgb = np.zeros((256, 256, 3), np.uint8)
        obs = observation(
            {
                "agentview": rgb,
                "robot0_eye_in_hand": rgb,
                "instruction": np.asarray("pick up the bowl"),
                "proprio": np.zeros(8, dtype=np.float32),
                "seed": np.asarray(0),
                "reset": np.asarray(True),
            },
            image_tools,
        )
        actions = np.asarray(policy.infer(obs)["actions"])
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
            raise ValueError("Unexpected warmup output")
        print("Warmup completed", file=sys.stderr)
        return
    initialized = False
    while (packet := request(sys.stdin.buffer)) is not None:
        inp = observation(packet, image_tools)
        if bool(packet["reset"]):
            # Pinned OpenPI JAX Policy advances its own key on each inference.
            policy._rng = jax.random.key(int(packet["seed"]))
            initialized = True
        if not initialized:
            raise RuntimeError("Missing episode boundary")
        actions = np.asarray(policy.infer(inp)["actions"])
        if (
            actions.ndim != 2
            or actions.shape[1] != 7
            or len(actions) < 5
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Invalid OpenPI action chunk")
        print(json.dumps(actions[:5].tolist(), allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Compile on synthetic inputs and exit without reading a policy request",
    )
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        serve(args.model, args.checkpoint, sys.__stdout__, warmup=args.warmup)
