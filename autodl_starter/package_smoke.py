"""Make a single transparent shell file from the committed synthetic smoke pipeline."""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/first_qlora.sh", "scripts/run_m0.sh", "scripts/train.sh",
    "autodl_starter/configs/smoke_qlora.yaml", "autodl_starter/mock/dataset_info.json",
    "autodl_starter/mock/smoke.json", "autodl_starter/prepare.py", "autodl_starter/panel.py",
    "autodl_starter/check_length.py", "autodl_starter/smoke_backend.py", "autodl_starter/bridge.py",
    "autodl_starter/training_env.py",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def pack(path):
    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--", *FILES):
        raise ValueError("Commit the smoke pipeline before packaging")
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", "umask 077",
             'export RUN="${RUN:-/root/autodl-tmp/charls_run}"',
             'if [[ ! -d "$RUN" ]]; then echo "找不到 M0 的 charls_run 目录，请检查实例和数据盘。" >&2; exit 1; fi',
             'mkdir -p "$RUN/tools"',
             'job=$(mktemp -d "$RUN/tools/smoke-code-XXXXXXXX")',
             'cd "$job"', "mkdir -p scripts autodl_starter/{configs,mock}",
             f"echo '{revision}' > .bundle-revision"]
    for name in FILES:
        raw = git("show", revision + ":" + name)
        if "\nEND_OF_SMOKE_FILE\n" in raw:
            raise ValueError("Here-document delimiter collision")
        lines.extend([f"cat > {name} <<'END_OF_SMOKE_FILE'", raw, "END_OF_SMOKE_FILE"])
    lines.append('exec bash scripts/first_qlora.sh "$@"')
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    pack(parser.parse_args().file)
