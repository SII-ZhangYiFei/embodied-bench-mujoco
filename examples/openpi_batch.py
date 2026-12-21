"""Fixed-shape OpenPI JAX batch inference for a local trusted simulator pool."""

import argparse
import functools
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

if __package__:
    from .openpi_worker import MODELS, load_policy, observation
else:
    from openpi_worker import MODELS, load_policy, observation


def build(policy, width):
    import jax
    import jax.numpy as jnp
    from openpi.models.model import Observation
    from openpi_client import image_tools

    shape = (1, policy._model.action_horizon, policy._model.action_dim)

    @functools.lru_cache(maxsize=256)
    def draw(seed, query):
        # Advance each episode's key exactly as the single-client policy does.
        key = jax.random.key(seed) if query == 0 else draw(seed, query - 1)[0]
        key, sample = jax.random.split(key)
        return key, jax.random.normal(sample, shape)

    def infer(batch):
        if not 1 <= len(batch) <= width:
            raise ValueError("Invalid number of pending requests")
        inputs = []
        noise = []
        for query, packet in batch:
            if not 0 <= query < 256 or bool(packet["reset"]) != (query == 0):
                raise ValueError("Inconsistent query index")
            inputs.append(policy._input_transform(observation(packet, image_tools)))
            noise.append(draw(int(packet["seed"]), query)[1])
        # Padding has no history. Only send the requested rows back.
        padded = inputs + [inputs[-1]] * (width - len(inputs))
        inputs = jax.tree.map(lambda *a: jnp.asarray(np.stack(a)), *padded)
        obs = Observation.from_dict(inputs)
        z = jnp.concatenate(noise + [noise[-1]] * (width - len(noise)))
        result = np.asarray(
            policy._sample_actions(
                jax.random.key(0), obs, noise=z, **policy._sample_kwargs
            )
        )
        states = np.asarray(inputs["state"])
        actions = np.stack(
            [
                policy._output_transform({"state": states[i], "actions": result[i]})[
                    "actions"
                ][:5]
                for i in range(len(batch))
            ]
        )
        if actions.shape != (len(batch), 5, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid policy response")
        return actions

    return infer


def probe(policy, infer, width):
    import jax
    from openpi_client import image_tools

    def packet(seed):
        rng = np.random.default_rng(seed)
        return {
            "agentview": rng.integers(0, 256, (256, 256, 3), np.uint8),
            "robot0_eye_in_hand": rng.integers(0, 256, (256, 256, 3), np.uint8),
            "instruction": np.asarray("put the bowl on the plate"),
            "proprio": np.zeros(8, np.float32),
            "reset": np.asarray(True),
            "seed": np.asarray(seed),
        }

    rows = [(0, packet(i)) for i in range(width)]
    first = infer(rows)
    np.testing.assert_allclose(infer(rows[::-1])[::-1], first, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(infer(rows[:1]), first[:1], rtol=1e-5, atol=1e-5)
    start = time.monotonic()
    for _ in range(8):
        infer(rows)
    print("seconds per full batch", (time.monotonic() - start) / 8, flush=True)
    policy._rng = jax.random.key(0)
    single = policy.infer(observation(rows[0][1], image_tools))["actions"][:5]
    print(
        "single vs batched max abs", float(np.abs(first[0] - single).max()), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--fd", type=int)
    a = p.parse_args()
    policy = load_policy(a.model, a.checkpoint)
    infer = build(policy, a.width)
    if a.fd is None:
        probe(policy, infer, a.width)
    else:
        with Connection(a.fd) as channel:
            while (requests := channel.recv()) is not None:
                channel.send(infer(requests))
