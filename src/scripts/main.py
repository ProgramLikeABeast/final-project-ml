"""Single entry point to run the full ML pipeline: baselines -> train -> validation -> test."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from file_env import load_yaml
from run_baselines import main as run_baselines
from train import train
from validation import validate
from test import test


def main() -> None:
    cfg = load_yaml()

    print("=== Step 1/4: Baselines ===")
    run_baselines()

    print("\n=== Step 2/4: Training ===")
    train(cfg)

    print("\n=== Step 3/4: Validation ===")
    validate(cfg)

    print("\n=== Step 4/4: Frozen Test ===")
    test(cfg)

    print("\nPlease check out the figures.")


if __name__ == "__main__":
    main()
