"""Run Step 4 sensor performance metric calculations from the project root."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_PATH = PROJECT_ROOT / "src" / "04_calculate_metrics.py"


def load_metrics_module():
    """Load the numbered Step 4 source file without altering its filename."""
    spec = spec_from_file_location("smartmat_calculate_metrics", METRICS_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load metric calculation script: {METRICS_PATH}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    load_metrics_module().main(PROJECT_ROOT)
