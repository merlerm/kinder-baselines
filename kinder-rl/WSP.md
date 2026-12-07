# PPO baselines on the WSP tasks

`wsp:<task>` environments wrap the task code of
[weight-modeling](https://github.com/giobin/weight-modeling) (private): the same
instances, object counts and padded input vector as the agent-written networks.
Training uses development seeds only (below 10^6), so the held-out suite stays unseen.

## Setup

```bash
git clone https://github.com/giobin/weight-modeling.git
git -C weight-modeling checkout 4646573
git clone -b wsp-rl-baselines https://github.com/merlerm/kinder-baselines.git
cd kinder-baselines
uv venv -p 3.12 .venv
uv pip install --python .venv/bin/python -r kinder-rl/requirements-wsp.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python --no-deps -e kinder-rl
export WM_ROOT=$PWD/../weight-modeling
cd kinder-rl && ../.venv/bin/python -m pytest -q tests/test_wsp_envs.py
```

## Train

One run (8 environment workers, one shared normalizer):

```bash
OMP_NUM_THREADS=1 ../.venv/bin/python -W ignore experiments/run_experiment.py \
  agent=ppo_motion2d_2_passages env_id=wsp:kinder_motion2d seed=0 \
  ++agent.args.async_envs=true ++agent.args.async_context=spawn \
  ++agent.args.shared_normalization=true
```

On Slurm, `experiments/wsp_slurm.sh` submits one array per task over seeds 0-4. A short
test first: `STEPS=20480 SEEDS=0 TIME=01:00:00 experiments/wsp_slurm.sh kinder_motion2d`.
Checkpoints: `runs/wsp:<task>/seed<N>/sparse/ppo_wsp:<task>/final_ckpt.pt`.

## Export and score

```bash
../.venv/bin/python experiments/export_wsp.py --checkpoint <final_ckpt.pt> \
  --task kinder_motion2d --out exports/<name>
cd $WM_ROOT && uv run python <kinder-rl>/experiments/score_wsp.py kinder_motion2d <export dir>
```

Scoring needs weight-modeling's Docker images and the held-out master seed file.
