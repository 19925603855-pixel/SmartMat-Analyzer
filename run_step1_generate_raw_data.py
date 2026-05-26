"""Run Step 1 raw instrument-like data generation from the project root."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
GENERATOR_PATH = PROJECT_ROOT / "src" / "01_generate_raw_data.py"


def load_generator_module():
    """Load the numbered Step 1 source file without altering its filename."""
    spec = spec_from_file_location("smartmat_generate_raw_data", GENERATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load generator script: {GENERATOR_PATH}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    load_generator_module().main(PROJECT_ROOT)
