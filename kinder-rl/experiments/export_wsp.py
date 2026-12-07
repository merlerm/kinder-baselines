"""Export a PPO actor trained on a ``wsp:`` task for weight-modeling's ``wm evaluate``.

Writes ``architecture.py`` (fixed architecture) and ``weights.npz``. The network applies
the training observation normalization and its +-10 clip, then the actor mean.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from kinder_rl.wsp_envs import WSPTaskEnv

# gymnasium 0.29 NormalizeObservation epsilon.
EPSILON = 1e-8
# Inputs whose training variance is below this never varied; they map to 0, as in training.
CONSTANT_VARIANCE = 1e-6

ARCHITECTURE = '''"""kinder-rl PPO actor mean: {inputs} -> normalize, clip +-10 -> {hidden} Tanh -> \
{hidden} Tanh -> {outputs}."""

import torch
from torch import nn

STATE_SIZE = 0


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros({inputs}))
        self.register_buffer("scale", torch.ones({inputs}))
        self.layers = nn.Sequential(
            nn.Linear({inputs}, {hidden}),
            nn.Tanh(),
            nn.Linear({hidden}, {hidden}),
            nn.Tanh(),
            nn.Linear({hidden}, {outputs}),
        )

    def forward(self, x: torch.Tensor, state: torch.Tensor):
        x = torch.clamp((x - self.mean) * self.scale, -10.0, 10.0)
        return self.layers(x), state


def build_network():
    return Network()
'''


def pooled_statistics(stats):
    """Mean and variance of all sub-environments' observations together."""
    counts = np.array([s["obs_count"] for s in stats])[:, None]
    means = np.array([s["obs_mean"] for s in stats])
    variances = np.array([s["obs_var"] for s in stats])
    mean = (counts * means).sum(0) / counts.sum()
    var = (counts * (variances + (means - mean) ** 2)).sum(0) / counts.sum()
    return mean, var


def load_network(path):
    source = Path(path).read_text()
    namespace = {}
    exec(compile(source, str(path), "exec"), namespace)  # pylint: disable=exec-used
    return namespace["build_network"]()


def sample_observations(task, episodes, steps, seed):
    """Development-seed observations under random actions."""
    env = WSPTaskEnv(task)
    env.action_space.seed(seed)
    observations = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        observations.append(obs)
        for _ in range(steps):
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            observations.append(obs)
            if terminated or truncated:
                break
    env.close()
    return np.array(observations, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", required=True, help="e.g. kinder_motion2d")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    stats = checkpoint.get("env_normalization_stats")
    if not stats:
        raise ValueError("Checkpoint has no observation normalization statistics")
    actor = {
        name.removeprefix("actor_mean."): tensor
        for name, tensor in checkpoint["network_state_dict"].items()
        if name.startswith("actor_mean.")
    }
    hidden, inputs = actor["0.weight"].shape
    outputs = actor["4.weight"].shape[0]
    spec_inputs = WSPTaskEnv(args.task).observation_space.shape[0]
    if inputs != spec_inputs:
        raise ValueError(f"Actor takes {inputs} inputs, task {args.task} has {spec_inputs}")

    mean, var = pooled_statistics(stats)
    constant = var < CONSTANT_VARIANCE
    scale = np.where(constant, 0.0, 1.0 / np.sqrt(var + EPSILON))

    args.out.mkdir(parents=True, exist_ok=True)
    architecture = args.out / "architecture.py"
    architecture.write_text(ARCHITECTURE.format(inputs=inputs, hidden=hidden, outputs=outputs))
    weights = {
        "mean": mean.astype(np.float32),
        "scale": scale.astype(np.float32),
        **{f"layers.{name}": tensor.numpy().astype(np.float32) for name, tensor in actor.items()},
    }
    np.savez(args.out / "weights.npz", **weights)

    # Check against kinder-rl's own policy on development observations.
    network = load_network(architecture)
    network.load_state_dict({name: torch.from_numpy(value) for name, value in weights.items()})
    observations = sample_observations(args.task, episodes=20, steps=50, seed=12345)
    reference = torch.nn.Sequential(
        torch.nn.Linear(inputs, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, outputs),
    )
    reference.load_state_dict(actor)
    x = torch.from_numpy(observations)
    with torch.no_grad():
        exported, _ = network(x, torch.zeros(len(x), 0))
        expected_pooled = reference(
            torch.clamp((x - torch.from_numpy(mean).float()) / torch.from_numpy(
                np.sqrt(var + EPSILON)).float(), -10, 10)
        )
        per_env = []
        for s in stats:
            m = torch.tensor(s["obs_mean"], dtype=torch.float32)
            sd = torch.sqrt(torch.tensor(s["obs_var"], dtype=torch.float32) + EPSILON)
            per_env.append(reference(torch.clamp((x - m) / sd, -10, 10)))
    print(f"exported {args.task}: {inputs} -> {hidden} -> {hidden} -> {outputs}, "
          f"{int(constant.sum())} constant inputs mapped to 0 "
          f"(indices {np.flatnonzero(constant).tolist()})")
    print(f"max |exported - pooled-statistics policy| on {len(x)} observations: "
          f"{(exported - expected_pooled).abs().max().item():.2e}")
    spread = max((p - expected_pooled).abs().max().item() for p in per_env)
    print(f"max |pooled - per-environment policy| (training normalizers differ): {spread:.2e}")
    print(f"wrote {architecture} and {args.out / 'weights.npz'}")


if __name__ == "__main__":
    main()
