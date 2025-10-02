"""Logging helpers for sim2act-mujoco.
Usage: from sim2act.logging import create_logger
"""
from __future__ import annotations
import logging
import sys
from typing import Any, Mapping

_LOGGERS: dict[str, logging.Logger] = {}


def create_logger(name: str = "sim2act") -> logging.Logger:
    if name in _LOGGERS:
        return _LOGGERS[name]
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%H:%M:%S"))
    if not logger.handlers:
        logger.addHandler(handler)
    logger.propagate = False
    _LOGGERS[name] = logger
    return logger


def log_config(logger: logging.Logger, title: str, config: Mapping[str, Any]) -> None:
    logger.info("%s:\n%s", title, _to_pretty(config))


def _to_pretty(config: Mapping[str, Any]) -> str:
    import json
    return json.dumps(config, indent=2, sort_keys=True)

