"""Offline SmolVLA worker. Run with LeRobot in its own interpreter, outside MuJoCo."""

import argparse
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np


def request(stream):
    header = stream.readline()
    if not header:
        return None
    size = int(header)
    if not 0 < size <= 32 * 1024**2:
        raise ValueError("Invalid packet length")
    with np.load(io.BytesIO(stream.read(size)), allow_pickle=False) as z:
        return dict(z)


def serve(weights, tokenizer, device, output):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file, load_model
    from transformers import AutoTokenizer

    with (weights / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8":
        raise ValueError("Unexpected SmolVLA checkpoint")
    cfg = PreTrainedConfig.from_pretrained(str(weights))
    cfg.load_vlm_weights = False
    cfg.vlm_model_name = str(tokenizer.resolve())
    cfg.device = device
    policy = SmolVLAPolicy(cfg)
    load_model(policy, str(weights / "model.safetensors"), strict=True)
    policy.to(device).eval()
    tok = AutoTokenizer.from_pretrained(str(tokenizer), padding_side="right")
    stats = load_file(
        str(weights / "policy_preprocessor_step_5_normalizer_processor.safetensors"),
        device=device,
    )
    act = load_file(
        str(weights / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"),
        device=device,
    )
    with torch.inference_mode():
        while (o := request(sys.stdin.buffer)) is not None:
            if set(o) != {
                "agentview",
                "robot0_eye_in_hand",
                "proprio",
                "instruction",
                "reset",
                "seed",
            }:
                raise ValueError(
                    "Expected two RGB views, instruction and proprioception"
                )
            if bool(o["reset"]):
                torch.manual_seed(int(o["seed"]))
                policy.reset()
            ids = tok(
                [str(o["instruction"]).rstrip() + "\n"],
                padding="max_length",
                max_length=48,
                truncation=True,
                return_tensors="pt",
            )
            state = torch.as_tensor(o["proprio"], device=device).float().reshape(1, 8)
            batch = {
                "observation.state": (state - stats["observation.state.mean"])
                / (stats["observation.state.std"] + 1e-8),
                "observation.language.tokens": ids.input_ids.to(device),
                "observation.language.attention_mask": ids.attention_mask.to(
                    device
                ).bool(),
            }
            for i, cam in enumerate(("agentview", "robot0_eye_in_hand"), 1):
                # MuJoCo Renderer has already flipped OpenGL rows. LIBERO training
                # rotates the native bottom-up buffer by 180 degrees.
                image = (
                    torch.as_tensor(o[cam][:, ::-1].copy(), device=device)
                    .permute(2, 0, 1)
                    .float()
                    / 255
                )
                batch[f"observation.images.camera{i}"] = image.unsqueeze(0)
            a = policy.predict_action_chunk(batch)[0, : cfg.n_action_steps]
            a = a * act["action.std"] + act["action.mean"]
            print(
                json.dumps(a.cpu().tolist(), allow_nan=False), flush=True, file=output
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        serve(args.weights, args.tokenizer, args.device, sys.__stdout__)
