#!/usr/bin/env python
"""Usage: python scripts/verify_install.py
Verifies core dependencies and reports CUDA availability."""
from __future__ import annotations
import importlib
import sys
import time

def banner(msg: str) -> None:
    print(f"[verify] {msg}")

def check_module(name: str, attr: str | None = None) -> None:
    t0 = time.time()
    try:
        module = importlib.import_module(name)
        dt = (time.time() - t0) * 1000.0
        if attr:
            value = getattr(module, attr, None)
            banner(f"import {name} (attr: {attr} -> {value}) ok in {dt:.1f} ms")
        else:
            banner(f"import {name} ok in {dt:.1f} ms")
    except Exception as exc:  # pragma: no cover - diagnostics
        banner(f"import {name} failed: {exc}")
        raise

def main() -> None:
    banner(f"python: {sys.version.replace(chr(10), ' ')}")
    check_module("torch", "__version__")
    import torch
    banner(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        banner(f"cuda device: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    check_module("mujoco")
    check_module("gymnasium")
    check_module("gymnasium_robotics")
    check_module("cv2", "__version__")
    check_module("ultralytics", "__version__")
    check_module("open_clip", "__version__")
    check_module("transformers", "__version__")
    banner("All requested imports succeeded.")

if __name__ == "__main__":
    main()
