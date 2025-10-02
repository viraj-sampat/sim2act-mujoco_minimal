ENV ?= $(strip $(shell powershell -NoLogo -NoProfile -Command "if (Test-Path '.conda-env-name') { (Get-Content '.conda-env-name' -TotalCount 1).Trim() }"))
ifeq ($(ENV),)
ENV := sim2act-mujoco
endif

PY := conda run --no-capture-output -n $(ENV) python

.PHONY: verify dataset train-det detect clip-lora ground pid rollouts train-diff diff eval

verify:
	@echo "[make] Using env $(ENV)"
	@$(PY) -m scripts.verify_install

dataset:
	@$(PY) -m sim.gen_dataset --num 2000 --res 384 --seed 0 --out data

train-det:
	@$(PY) -m models.rtdetr_finetune --data data --epochs 4 --fp16

compare-det:
	@$(PY) scripts/compare_rtdetr.py --data data/ultralytics_data.yaml --imgsz 384

detect:
	@$(PY) -m run.detect --images "data/images/*.png"

clip-lora:
	@$(PY) -m models.clip_lora_train --data data --rank 8 --epochs 10

ground:
	@$(PY) -m run.ground --detections experiments/logs/perception.jsonl --text "pick the red cylinder"

pid:
	@$(PY) -m run.control_pid --goal "pick the red cylinder"

rollouts:
	@$(PY) -m run.collect_rollouts --episodes 120 --horizon 8

train-diff:
	@$(PY) -m models.diffusion_head --train --data experiments/rollouts --steps 5000

diff:
	@$(PY) -m run.control_diffusion --goal "place near the blue cube"

eval:
	@$(PY) -m eval.metrics --logs experiments
