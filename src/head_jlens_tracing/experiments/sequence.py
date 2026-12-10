"""Run successive Qwen experiments with an optional shared GPU session."""
import argparse
import gc
import json
from pathlib import Path

import torch

from . import mechanism, replication, value_positions
from .pipeline import Session

STAGES = {"replication": replication.main, "mechanism": mechanism.main,
          "value_positions": value_positions.main}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--release-between", action="store_true",
                        help="Unload the model and clear unused CUDA allocations after each stage")
    parser.add_argument("stages", nargs="+", choices=STAGES)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    session = None
    key = None

    def load(profile, offline, revision):
        nonlocal session, key
        requested = (profile, offline, revision)
        if session is None:
            session = Session(profile, offline, revision=revision)
            key = requested
        elif key != requested:
            raise ValueError("Stages requested different checkpoints or loading modes")
        return session

    for i, stage in enumerate(args.stages, 1):
        output = args.run_dir / f"{i:02d}-{stage}"
        print(f"Starting {stage}: {output}", flush=True)
        STAGES[stage](["--run-dir", str(output)], session_factory=load)
        status = json.loads((output / "status.json").read_text())["status"]
        if args.release_between:
            session = None
            gc.collect()
            torch.cuda.empty_cache()
        if status == "gate_failed":
            print(f"Stopped after behavioral gate: {output}", flush=True)
            break


if __name__ == "__main__":
    main()
