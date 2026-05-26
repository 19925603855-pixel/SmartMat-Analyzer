"""Run Step 5 visualization and final Markdown reporting from the project root."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = PROJECT_ROOT / "src" / "05_visualize_and_report.py"


def load_module():
    """Load the numbered Step 5 script without changing its filename."""
    spec = spec_from_file_location("smartmat_visualize_and_report", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Step 5 script: {SCRIPT_PATH}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    load_module().main(PROJECT_ROOT)
