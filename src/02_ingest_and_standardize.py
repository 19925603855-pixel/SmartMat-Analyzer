"""Ingest and standardize raw SmartMat instrument exports without cleaning them."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "material_name",
    "device_id",
    "trial_id",
    "source_file",
    "time_s",
    "force_N",
    "pressure_kPa",
    "signal",
    "signal_type",
    "temperature_C",
    "operator",
    "notes",
    "sensor_area_mm2",
    "nominal_thickness_um",
]

COLUMN_ALIASES = {
    "Time(ms)": "time_ms",
    "Timestamp_ms": "time_ms",
    "t_ms": "time_ms",
    "Time_ms": "time_ms",
    "Force(N)": "force_N",
    "Load_N": "force_N",
    "Applied_Force_N": "force_N",
    "Force_N": "force_N",
    "Voltage(V)": "signal",
    "Sensor_Output_V": "signal",
    "V_out": "signal",
    "Voltage_V": "signal",
    "Temperature(C)": "temperature_C",
    "Temp_C": "temperature_C",
    "Temperature_C": "temperature_C",
    "Device_ID": "device_id",
    "DeviceID": "device_id",
    "Sensor_ID": "device_id",
    "Trial_ID": "trial_id",
    "TrialID": "trial_id",
    "Trial": "trial_id",
    "Operator": "operator",
    "Notes": "notes",
    "Note": "notes",
    "Phase": "notes",
    "Status": "notes",
}

REQUIRED_RAW_COLUMNS = {"time_ms", "force_N", "signal"}


def _normalize_trial_id(value: object) -> str | pd.NA:
    """Represent trial identifiers consistently while retaining missing IDs."""
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text.zfill(2) if text.isdigit() else text


def _compact_text(value: str) -> str:
    """Create a comparison key insensitive to spaces, underscores, and hyphens."""
    return re.sub(r"[^a-z0-9]", "", value.lower())


def load_metadata(metadata_path: Path) -> pd.DataFrame:
    """Load trial metadata needed to identify devices and calculate pressure."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    metadata = pd.read_csv(
        metadata_path,
        dtype={"device_id": "string", "trial_id": "string", "raw_file_name": "string"},
    )
    required = {
        "material_name",
        "device_id",
        "trial_id",
        "sensor_area_mm2",
        "nominal_thickness_um",
        "signal_type",
        "raw_file_name",
    }
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")
    metadata["trial_id"] = metadata["trial_id"].map(_normalize_trial_id).astype("string")
    return metadata


def list_raw_files(raw_directory: Path) -> list[Path]:
    """Return text-based raw exports in deterministic filename order."""
    if not raw_directory.exists():
        raise FileNotFoundError(f"Raw export directory not found: {raw_directory}")
    return sorted(
        (
            path
            for path in raw_directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".csv", ".txt"}
        ),
        key=lambda path: path.name.lower(),
    )


def read_raw_file(raw_path: Path) -> pd.DataFrame:
    """Parse a raw export while skipping its comment-prefixed instrument header."""
    return pd.read_csv(raw_path, comment="#", sep=None, engine="python")


def standardize_column_names(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Map known instrument channel aliases into a common naming scheme."""
    standardized = raw_data.rename(columns=COLUMN_ALIASES).copy()
    missing = REQUIRED_RAW_COLUMNS.difference(standardized.columns)
    if missing:
        raise ValueError(f"Missing required measurement channels: {sorted(missing)}")
    for optional_column in ("temperature_C", "device_id", "trial_id", "operator", "notes"):
        if optional_column not in standardized.columns:
            standardized[optional_column] = pd.NA
    return standardized


def infer_material_and_trial_from_filename(
    raw_file_name: str, metadata: pd.DataFrame
) -> tuple[str | None, str | None]:
    """Infer the material/trial pair for exports lacking an exact metadata link."""
    filename_key = _compact_text(Path(raw_file_name).stem)
    inferred_material = None
    for material_name in metadata["material_name"].dropna().unique():
        if _compact_text(str(material_name)) in filename_key:
            inferred_material = str(material_name)
            break
    trial_match = re.search(r"trial[_\-\s]*(\d+)", Path(raw_file_name).stem, re.IGNORECASE)
    inferred_trial = (
        _normalize_trial_id(trial_match.group(1)) if trial_match else None
    )
    return inferred_material, inferred_trial


def merge_metadata(raw_file_name: str, metadata: pd.DataFrame) -> pd.Series:
    """Find one metadata row, preferring a direct raw filename match."""
    direct_match = metadata.loc[metadata["raw_file_name"] == raw_file_name]
    if len(direct_match) == 1:
        return direct_match.iloc[0]
    if len(direct_match) > 1:
        raise ValueError(f"Multiple metadata records matched {raw_file_name}")

    material_name, trial_id = infer_material_and_trial_from_filename(
        raw_file_name, metadata
    )
    fallback_match = metadata.loc[
        (metadata["material_name"] == material_name)
        & (metadata["trial_id"] == trial_id)
    ]
    if len(fallback_match) != 1:
        raise ValueError(f"Unable to match metadata for {raw_file_name}")
    return fallback_match.iloc[0]


def convert_units(data: pd.DataFrame, sensor_area_mm2: float) -> pd.DataFrame:
    """Convert timestamps and force units without modifying raw measurements."""
    converted = data.copy()
    converted["time_s"] = pd.to_numeric(converted["time_ms"], errors="coerce") / 1000.0
    converted["force_N"] = pd.to_numeric(converted["force_N"], errors="coerce")
    converted["signal"] = pd.to_numeric(converted["signal"], errors="coerce")
    converted["temperature_C"] = pd.to_numeric(
        converted["temperature_C"], errors="coerce"
    )
    converted["pressure_kPa"] = converted["force_N"] / (float(sensor_area_mm2) * 1e-6) / 1000.0
    return converted


def build_standardized_dataframe(
    raw_path: Path, raw_data: pd.DataFrame, metadata_record: pd.Series
) -> pd.DataFrame:
    """Construct the exact standardized output fields for one raw export."""
    standardized = standardize_column_names(raw_data)
    standardized = convert_units(standardized, metadata_record["sensor_area_mm2"])
    raw_device_ids = standardized["device_id"].astype("string")
    raw_trial_ids = standardized["trial_id"].map(_normalize_trial_id).astype("string")

    output = pd.DataFrame(index=standardized.index)
    output["material_name"] = metadata_record["material_name"]
    output["device_id"] = raw_device_ids.fillna(metadata_record["device_id"])
    output["trial_id"] = raw_trial_ids.fillna(metadata_record["trial_id"])
    output["source_file"] = raw_path.name
    output["time_s"] = standardized["time_s"]
    output["force_N"] = standardized["force_N"]
    output["pressure_kPa"] = standardized["pressure_kPa"]
    output["signal"] = standardized["signal"]
    output["signal_type"] = metadata_record["signal_type"]
    output["temperature_C"] = standardized["temperature_C"]
    output["operator"] = standardized["operator"]
    output["notes"] = standardized["notes"]
    output["sensor_area_mm2"] = metadata_record["sensor_area_mm2"]
    output["nominal_thickness_um"] = metadata_record["nominal_thickness_um"]
    return output[EXPECTED_COLUMNS]


def validate_standardized_output(output_path: Path) -> list[str]:
    """Return validation errors for a Step 2 standardized output, if any."""
    errors: list[str] = []
    if not output_path.exists():
        return [f"Standardized output does not exist: {output_path}"]

    standardized = pd.read_csv(output_path, dtype={"trial_id": "string"})
    if list(standardized.columns) != EXPECTED_COLUMNS:
        errors.append("Output columns do not exactly match the standardized schema.")
    if "pressure_kPa" not in standardized.columns or not standardized["pressure_kPa"].notna().any():
        errors.append("pressure_kPa was not calculated for any rows.")
    if "source_file" not in standardized.columns or standardized["source_file"].nunique() != 15:
        errors.append("Expected 15 unique source file names in standardized output.")
    if "material_name" not in standardized.columns or standardized["material_name"].nunique() < 5:
        errors.append("Expected at least 5 material types in standardized output.")
    return errors


def _print_summary(
    raw_files: list[Path],
    processed_files: list[str],
    failed_files: list[str],
    standardized: pd.DataFrame,
    output_path: Path,
) -> None:
    """Print a transparent ingestion summary without changing any observations."""
    duplicate_rows = int(standardized.duplicated().sum())
    materials = sorted(standardized["material_name"].dropna().unique().tolist())
    print("\nStep 2 standardization summary")
    print(f"- Raw files found: {len(raw_files)}")
    print(f"- Raw files successfully processed: {len(processed_files)}")
    print(f"- Rows in standardized output: {len(standardized)}")
    print(f"- Materials found: {', '.join(materials)}")
    print(f"- Rows with missing signal: {int(standardized['signal'].isna().sum())}")
    print(f"- Rows with missing force: {int(standardized['force_N'].isna().sum())}")
    print(f"- Duplicate rows detected (retained): {duplicate_rows}")
    print(f"- Output file: {output_path}")
    if failed_files:
        print(f"- Failed files: {', '.join(failed_files)}")
    else:
        print("- Failed files: none")


def main(project_root: Path | None = None) -> None:
    """Read all raw exports and save one standardized, uncleaned CSV."""
    root = project_root or Path(__file__).resolve().parents[1]
    raw_directory = root / "data" / "raw_instrument_exports"
    metadata_path = root / "data" / "metadata" / "sensor_metadata.csv"
    output_path = root / "data" / "processed" / "standardized_sensor_data.csv"

    metadata = load_metadata(metadata_path)
    raw_files = list_raw_files(raw_directory)
    standardized_frames: list[pd.DataFrame] = []
    processed_files: list[str] = []
    failed_files: list[str] = []

    for raw_path in raw_files:
        try:
            raw_data = read_raw_file(raw_path)
            metadata_record = merge_metadata(raw_path.name, metadata)
            standardized_frames.append(
                build_standardized_dataframe(raw_path, raw_data, metadata_record)
            )
            processed_files.append(raw_path.name)
        except Exception as error:
            failed_files.append(raw_path.name)
            print(f"Warning: unable to process {raw_path.name}: {error}")

    if not standardized_frames:
        raise RuntimeError("No raw files were successfully processed.")

    standardized_output = pd.concat(standardized_frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    standardized_output.to_csv(output_path, index=False, lineterminator="\n")
    _print_summary(
        raw_files, processed_files, failed_files, standardized_output, output_path
    )

    validation_errors = validate_standardized_output(output_path)
    if validation_errors:
        print("\nValidation failed:")
        for error in validation_errors:
            print(f"- {error}")
    else:
        print("\nValidation passed: standardized output schema and source coverage confirmed.")


if __name__ == "__main__":
    main()
