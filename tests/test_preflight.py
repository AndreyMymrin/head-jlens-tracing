import json
import subprocess
import sys
from pathlib import Path


def test_cpu_preflight():
    config = Path(__file__).resolve().parents[1] / "configs/experiments/boxes/pilot.json"
    result = subprocess.run(
        [sys.executable, "-m", "head_jlens_tracing.cli", "preflight",
         "--config", str(config), "--device", "cpu"],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(result.stdout)
    assert report["experiment"] == "boxes-pilot"
    assert report["device"] == "cpu"
