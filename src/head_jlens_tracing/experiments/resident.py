"""Interactive single-user GPU session. Type an experiment name after updating the checkout."""
import gc
import importlib
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path


def main():
    session = None
    key = None

    def load(profile, offline, revision):
        nonlocal session, key
        requested = (profile, offline, revision)
        if session is None:
            from .pipeline import Session
            session = Session(profile, offline, revision=revision)
            key = requested
        elif key != requested:
            raise ValueError("Different checkpoint or loading mode. Type release first.")
        return session

    print("Enter a stage name, release, or quit.", flush=True)
    while True:
        try:
            name = input("qwen> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if name == "quit":
            break
        if name == "release":
            session = None
            gc.collect()
            import torch
            torch.cuda.empty_cache()
            print("Released model.")
            continue
        if not name.isidentifier():
            print("Enter a module name under head_jlens_tracing.experiments.")
            continue
        try:
            # Keep third-party CUDA runtime and the live Session instance in memory.
            # Import experiment code and project helpers from the current checkout.
            for module in list(sys.modules):
                if module.startswith("head_jlens_tracing.") and module != __name__:
                    del sys.modules[module]
            importlib.invalidate_caches()
            stage = importlib.import_module(f"head_jlens_tracing.experiments.{name}")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            root = Path("/workspace/results") / f"qwen-{name}-{stamp}"
            print(f"Run directory: {root}", flush=True)
            stage.main(["--run-dir", str(root)], session_factory=load)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
