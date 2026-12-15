"""Resolve the Torch stack before creating the AutoDL training venv."""

import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Standard Linux x86_64 PyPI wheels ship with CUDA runtime dependencies.
ISOLATED = {"torch": "2.7.1", "torchvision": "0.22.1", "torchaudio": "2.7.1"}


def plan(installed):
    """An incompatible image cannot be pinned as the training constraint."""
    match = re.match(r"^(\d+)\.(\d+)", installed["torch"])
    if not match:
        raise ValueError("Cannot determine the image's PyTorch version")
    if tuple(map(int, match.groups())) < (2, 4):
        return "qlora-torch271-env", ISOLATED.copy()
    return "qlora-env", installed.copy()


def main():
    installed = {"torch": version("torch")}
    for name in ("torchvision", "torchaudio"):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            pass
    name, packages = plan(installed)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text("".join(f"{k}=={v}\n" for k, v in packages.items()), encoding="utf-8")
    print(name)


if __name__ == "__main__":
    main()
