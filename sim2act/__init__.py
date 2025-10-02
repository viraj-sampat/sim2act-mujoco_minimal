"""Core utilities for the sim2act-mujoco project."""
from importlib.metadata import PackageNotFoundError, version

def package_version(name: str) -> str:
    """Return the installed version if available."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"
