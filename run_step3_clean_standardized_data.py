"""Run Step 3 data cleaning from the project root."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
CLEANER_PATH = PROJECT_ROOT / "src" / "03_clean_data.py"


def load_cleaner_module():
    """Load the numbered Step 3 source file without altering its filename."""
    spec = spec_from_file_location("smartmat_clean_data", CLEANER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load cleaning script: {CLEANER_PATH}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    load_cleaner_module().main(PROJECT_ROOT)
