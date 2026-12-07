#!/bin/bash
# Submit PPO on the WSP tasks: one Slurm array per task, one array element per seed.
# Usage: experiments/wsp_slurm.sh [TASK ...]   (default: all eight)
# Env: PARTITION (cpu-galvani), SEEDS (0-4), STEPS (1000000), TIME (24:00:00), VENV (../.venv)
set -euo pipefail
cd "$(dirname "$0")/.."

PARTITION=${PARTITION:-cpu-galvani}
SEEDS=${SEEDS:-0-4}
STEPS=${STEPS:-1000000}
TIME=${TIME:-24:00:00}
VENV=${VENV:-$(realpath ../.venv)}
: "${WM_ROOT:?Set WM_ROOT to the weight-modeling checkout}"

# task  kinder-rl agent config  memory
CONFIGS="
kinder_motion2d             ppo_motion2d_2_passages     6G
kinder_stick_button2d       ppo_stickbutton2d_3_buttons 6G
kinder_dyn_obstruction2d    ppo_dynobstruction2d        6G
kinder_dyn_push_pull_hook2d ppo_dynpushpullhook2d       6G
kinder_base_motion3d        ppo_basemotion3d            16G
kinder_transport3d          ppo_transport3d             16G
kinder_shelf3d              ppo_shelf3d                 16G
kinder_sweep_into_drawer3d  ppo_shelf3d                 16G
"
TASKS=("$@")
mkdir -p slurm_logs

while read -r task agent mem; do
  [[ -z $task ]] && continue
  if ((${#TASKS[@]})) && [[ ! " ${TASKS[*]} " =~ " $task " ]]; then continue; fi
  envs=$(awk '/num_envs:/ {print $2}' "experiments/conf/agent/$agent.yaml")
  # One core per environment worker plus one for the PPO update.
  sbatch --parsable \
    --job-name="wsp-ppo-$task" --partition="$PARTITION" --array="$SEEDS" \
    --cpus-per-task=$((envs + 1)) --mem="$mem" --time="$TIME" \
    --output="slurm_logs/%x-%a-%j.out" \
    --export=ALL,WM_ROOT="$WM_ROOT",OMP_NUM_THREADS=1,MKL_NUM_THREADS=1 \
    --wrap="$VENV/bin/python -W ignore experiments/run_experiment.py \
      agent=$agent env_id=wsp:$task seed=\$SLURM_ARRAY_TASK_ID \
      agent.args.total_timesteps=$STEPS eval_episodes=20 \
      ++agent.args.async_envs=true ++agent.args.async_context=spawn \
      ++agent.args.shared_normalization=true"
done <<< "$CONFIGS"
