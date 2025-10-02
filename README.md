# Sim2Act-MuJoCo

A weekend-friendly end-to-end pipeline for MuJoCo tabletop manipulation: synthetic data generation, detection fine-tuning, CLIP text-side LoRA, grounding via score fusion, PID and diffusion control, plus evaluation utilities.

## Quickstart
```
bash scripts/setup_conda.sh
conda activate $(cat .conda-env-name)
python scripts/verify_install.py
```

Then populate the dataset, train models, and run evaluation:
```
make dataset
make train-det
make detect
make clip-lora
make ground
make pid
make rollouts
make train-diff
make diff
make eval
```

Key results are written under `experiments/` (checkpoints, logs, `report.json`).

## Repository Layout
```
sim2act-mujoco/
  configs/            # Default hyperparameters (YAML)
  eval/               # Metrics aggregation and ablations
  models/             # Detector, CLIP-LoRA, diffusion head, tracking
  run/                # Detection, grounding, control entry points
  sim/                # MuJoCo scene wrapper and data synthesis
  scripts/            # Environment setup and verification helpers
  experiments/        # Generated logs, checkpoints, rollouts
  data/               # Synthetic dataset (generated)
```

All paths are resolved relative to the repo root; outputs are created on demand.
