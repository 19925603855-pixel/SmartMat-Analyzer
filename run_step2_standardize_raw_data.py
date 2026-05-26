"""Run Step 2 raw data ingestion and standardization from the project root."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
STANDARDIZER_PATH = PROJECT_ROOT / "src" / "02_ingest_and_standardize.py"


def load_standardizer_module():
    """Load the numbered Step 2 source file without altering its filename."""
    spec = spec_from_file_location("smartmat_ingest_and_standardize", STANDARDIZER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load standardization script: {STANDARDIZER_PATH}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    load_standardizer_module().main(PROJECT_ROOT)
