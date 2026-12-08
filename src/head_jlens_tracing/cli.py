"""Run a preflight check from the repository root."""

import argparse
import json
import os
import platform
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preflight"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = json.load(stream)
    report = {
        "experiment": config["experiment"],
        "python": platform.python_version(),
        "device": args.device,
    }
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            parser.exit(1, "CUDA unavailable. Check the GPU, driver and PyTorch wheel.\n")
        x = torch.eye(2, device="cuda")
        if not torch.equal(x @ x, x):
            parser.exit(1, "CUDA matrix multiplication failed.\n")
        report.update(
            torch=torch.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
