"""Deterministic seeding utilities.
Usage: from sim2act.random import seed_everything
"""
from __future__ import annotations
import os
import random
from typing import Optional
import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - optional
    torch = None  # type: ignore


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)

