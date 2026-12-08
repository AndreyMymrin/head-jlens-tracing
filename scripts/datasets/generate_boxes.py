"""CLI for the versioned boxes dataset."""
import argparse
import json
from pathlib import Path

from head_jlens_tracing.datasets.boxes import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/datasets/boxes-v1.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/boxes-v1"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print(json.dumps(generate(config, args.output), indent=2))


if __name__ == "__main__":
    main()
