"""Clean standardized SmartMat sensor data while preserving measurement lineage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_COLUMNS = [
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

FINAL_COLUMNS = [
    "material_name",
    "device_id",
    "trial_id",
    "source_file",
    "time_s",
    "force_N_raw",
    "pressure_kPa_raw",
    "signal_raw",
    "temperature_C_raw",
    "force_N",
    "pressure_kPa",
    "signal",
    "signal_clean",
    "signal_baseline_corrected",
    "signal_smoothed",
    "signal_type",
    "temperature_C",
    "operator",
    "notes",
    "sensor_area_mm2",
    "nominal_thickness_um",
    "signal_outlier_flag",
    "force_negative_flag",
    "pressure_negative_flag",
    "cleaning_status",
]

LOG_COLUMNS = [
    "source_file",
    "material_name",
    "rows_before",
    "rows_after",
    "exact_duplicates_removed",
    "missing_time_before",
    "missing_force_before",
    "missing_pressure_before",
    "missing_signal_before",
    "missing_temperature_before",
    "rows_dropped_due_to_missing_essential_values",
    "force_interpolated_count",
    "signal_interpolated_count",
    "temperature_filled_count",
    "signal_outlier_count",
    "negative_force_count",
    "negative_pressure_count",
    "baseline_value",
    "final_missing_essential_values",
]

ESSENTIAL_COLUMNS = ["time_s", "force_N", "pressure_kPa", "signal"]
SORT_COLUMNS = ["material_name", "device_id", "trial_id", "source_file", "time_s"]


def load_standardized_data(input_path: Path) -> pd.DataFrame:
    """Load Step 2 output or stop with a clear source-file error."""
    if not input_path.exists():
        raise FileNotFoundError(
            "Standardized input data was not found. Run Step 2 first: "
            f"{input_path}"
        )
    data = pd.read_csv(input_path, dtype={"trial_id": "string"})
    missing_columns = [column for column in INPUT_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            f"Standardized input is missing required columns: {missing_columns}"
        )
    return data[INPUT_COLUMNS].copy()


def add_raw_backup_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Preserve the standardized measurement values before any cleaning action."""
    backed_up = data.copy()
    backed_up["force_N_raw"] = backed_up["force_N"]
    backed_up["pressure_kPa_raw"] = backed_up["pressure_kPa"]
    backed_up["signal_raw"] = backed_up["signal"]
    backed_up["temperature_C_raw"] = backed_up["temperature_C"]
    return backed_up


def create_cleaning_log(data: pd.DataFrame) -> pd.DataFrame:
    """Initialize one audit record per source file from the untouched input."""
    records: list[dict[str, object]] = []
    for source_file, group in data.groupby("source_file", sort=True, dropna=False):
        records.append(
            {
                "source_file": source_file,
                "material_name": group["material_name"].iloc[0],
                "rows_before": len(group),
                "rows_after": 0,
                "exact_duplicates_removed": 0,
                "missing_time_before": int(group["time_s"].isna().sum()),
                "missing_force_before": int(group["force_N"].isna().sum()),
                "missing_pressure_before": int(group["pressure_kPa"].isna().sum()),
                "missing_signal_before": int(group["signal"].isna().sum()),
                "missing_temperature_before": int(group["temperature_C"].isna().sum()),
                "rows_dropped_due_to_missing_essential_values": 0,
                "force_interpolated_count": 0,
                "signal_interpolated_count": 0,
                "temperature_filled_count": 0,
                "signal_outlier_count": 0,
                "negative_force_count": 0,
                "negative_pressure_count": 0,
                "baseline_value": np.nan,
                "final_missing_essential_values": 0,
            }
        )
    return pd.DataFrame(records, columns=LOG_COLUMNS).set_index("source_file", drop=False)


def remove_exact_duplicates(
    data: pd.DataFrame, cleaning_log: pd.DataFrame
) -> pd.DataFrame:
    """Drop only rows identical across all original and backup fields."""
    duplicate_mask = data.duplicated(keep="first")
    duplicate_counts = data.loc[duplicate_mask].groupby("source_file").size()
    for source_file, count in duplicate_counts.items():
        cleaning_log.loc[source_file, "exact_duplicates_removed"] = int(count)
    return data.loc[~duplicate_mask].copy()


def handle_missing_values_by_file(
    data: pd.DataFrame, cleaning_log: pd.DataFrame
) -> pd.DataFrame:
    """Impute limited missing channels inside each trial and drop unresolved essentials."""
    processed_groups: list[pd.DataFrame] = []
    for source_file, group in data.groupby("source_file", sort=False, dropna=False):
        group = group.copy()
        group["_interpolated_flag"] = False

        missing_time = group["time_s"].isna()
        group = group.loc[~missing_time].copy()

        original_force_missing = group["force_N"].isna()
        original_signal_missing = group["signal"].isna()
        original_temperature_missing = group["temperature_C"].isna()

        group["force_N"] = group["force_N"].interpolate(
            method="linear", limit_area="inside"
        )
        group["signal"] = group["signal"].interpolate(
            method="linear", limit_area="inside"
        )
        temperature_median = group["temperature_C"].median()
        if pd.notna(temperature_median):
            group["temperature_C"] = group["temperature_C"].fillna(temperature_median)

        force_filled = original_force_missing & group["force_N"].notna()
        signal_filled = original_signal_missing & group["signal"].notna()
        temperature_filled = original_temperature_missing & group["temperature_C"].notna()
        group["_interpolated_flag"] = force_filled | signal_filled

        cleaning_log.loc[source_file, "force_interpolated_count"] = int(force_filled.sum())
        cleaning_log.loc[source_file, "signal_interpolated_count"] = int(signal_filled.sum())
        cleaning_log.loc[source_file, "temperature_filled_count"] = int(
            temperature_filled.sum()
        )

        unresolved_before_pressure = group[["time_s", "force_N", "signal"]].isna().any(axis=1)
        dropped_count = int(missing_time.sum() + unresolved_before_pressure.sum())
        group = group.loc[~unresolved_before_pressure].copy()
        cleaning_log.loc[
            source_file, "rows_dropped_due_to_missing_essential_values"
        ] = dropped_count
        processed_groups.append(group)

    return pd.concat(processed_groups, ignore_index=True)


def recalculate_pressure(
    data: pd.DataFrame, cleaning_log: pd.DataFrame
) -> pd.DataFrame:
    """Clip impossible loads, recompute pressure, and remove unresolved essentials."""
    recalculated = data.copy()
    preclip_pressure = recalculated["force_N"] / (
        recalculated["sensor_area_mm2"] * 1e-6
    ) / 1000.0
    recalculated["force_negative_flag"] = recalculated["force_N"] < 0
    recalculated["pressure_negative_flag"] = (
        (recalculated["pressure_kPa_raw"] < 0) | (preclip_pressure < 0)
    ).fillna(False)
    recalculated["force_N"] = recalculated["force_N"].clip(lower=0)
    recalculated["pressure_kPa"] = recalculated["force_N"] / (
        recalculated["sensor_area_mm2"] * 1e-6
    ) / 1000.0
    recalculated["pressure_kPa"] = recalculated["pressure_kPa"].clip(lower=0)

    for source_file, group in recalculated.groupby("source_file", sort=False):
        cleaning_log.loc[source_file, "negative_force_count"] = int(
            group["force_negative_flag"].sum()
        )
        cleaning_log.loc[source_file, "negative_pressure_count"] = int(
            group["pressure_negative_flag"].sum()
        )
        unresolved = group[ESSENTIAL_COLUMNS].isna().any(axis=1)
        cleaning_log.loc[
            source_file, "rows_dropped_due_to_missing_essential_values"
        ] += int(unresolved.sum())
    return recalculated.loc[
        ~recalculated[ESSENTIAL_COLUMNS].isna().any(axis=1)
    ].copy()


def flag_and_correct_outliers(
    data: pd.DataFrame, cleaning_log: pd.DataFrame
) -> pd.DataFrame:
    """Flag only extreme local signal spikes and interpolate corrected copies."""
    corrected_groups: list[pd.DataFrame] = []
    for source_file, group in data.groupby("source_file", sort=False):
        group = group.copy()
        local_median = group["signal"].rolling(window=11, center=True, min_periods=5).median()
        local_residual = (group["signal"] - local_median).abs()
        local_mad = local_residual.rolling(window=101, center=True, min_periods=21).median()
        robust_scale = 1.4826 * local_mad
        threshold = (9.0 * robust_scale).clip(lower=0.10)
        group["signal_outlier_flag"] = (
            local_residual.gt(threshold) & local_median.notna() & threshold.notna()
        )

        group["signal_clean"] = group["signal"].mask(group["signal_outlier_flag"])
        group["signal_clean"] = group["signal_clean"].interpolate(
            method="linear", limit_area="inside"
        )
        group["signal_clean"] = group["signal_clean"].fillna(group["signal"])
        cleaning_log.loc[source_file, "signal_outlier_count"] = int(
            group["signal_outlier_flag"].sum()
        )
        corrected_groups.append(group)
    return pd.concat(corrected_groups, ignore_index=True)


def apply_baseline_correction(
    data: pd.DataFrame, cleaning_log: pd.DataFrame
) -> pd.DataFrame:
    """Subtract each trial's median low-pressure response from its cleaned signal."""
    corrected_groups: list[pd.DataFrame] = []
    for source_file, group in data.groupby("source_file", sort=False):
        group = group.copy()
        low_pressure_region = group.loc[group["pressure_kPa"] <= 1.0, "signal_clean"]
        if low_pressure_region.notna().sum() >= 20:
            baseline_values = low_pressure_region
        else:
            first_region_size = max(1, int(np.ceil(len(group) * 0.05)))
            baseline_values = group["signal_clean"].iloc[:first_region_size]
        baseline = float(baseline_values.median())
        group["signal_baseline_corrected"] = group["signal_clean"] - baseline
        cleaning_log.loc[source_file, "baseline_value"] = baseline
        corrected_groups.append(group)
    return pd.concat(corrected_groups, ignore_index=True)


def smooth_signal(data: pd.DataFrame) -> pd.DataFrame:
    """Apply light seven-point median smoothing to the baseline-corrected signal."""
    smoothed_groups: list[pd.DataFrame] = []
    for _, group in data.groupby("source_file", sort=False):
        group = group.copy()
        group["signal_smoothed"] = group["signal_baseline_corrected"].rolling(
            window=7, center=True, min_periods=1
        ).median()
        smoothed_groups.append(group)
    return pd.concat(smoothed_groups, ignore_index=True)


def add_cleaning_status(data: pd.DataFrame) -> pd.DataFrame:
    """Record which targeted transformations affect each retained observation."""
    completed = data.copy()
    statuses: list[str] = []
    for interpolated, outlier, negative_force, negative_pressure in zip(
        completed["_interpolated_flag"],
        completed["signal_outlier_flag"],
        completed["force_negative_flag"],
        completed["pressure_negative_flag"],
    ):
        row_status = []
        if interpolated:
            row_status.append("interpolated")
        if outlier:
            row_status.append("outlier_corrected")
        if negative_force or negative_pressure:
            row_status.append("clipped")
        statuses.append(";".join(row_status) if row_status else "cleaned")
    completed["cleaning_status"] = statuses
    return completed


def finalize_cleaning_log(
    cleaned_data: pd.DataFrame, cleaning_log: pd.DataFrame
) -> pd.DataFrame:
    """Complete retained-row and post-cleaning missing-value fields in the log."""
    for source_file, group in cleaned_data.groupby("source_file", sort=False):
        cleaning_log.loc[source_file, "rows_after"] = len(group)
        cleaning_log.loc[source_file, "final_missing_essential_values"] = int(
            group[ESSENTIAL_COLUMNS].isna().sum().sum()
        )
    return cleaning_log.reset_index(drop=True)[LOG_COLUMNS]


def validate_cleaned_output(
    cleaned_path: Path, log_path: Path
) -> list[str]:
    """Return errors if Step 3 deliverables are incomplete or inconsistent."""
    errors: list[str] = []
    if not cleaned_path.exists():
        errors.append(f"Cleaned output does not exist: {cleaned_path}")
        return errors
    if not log_path.exists():
        errors.append(f"Cleaning log does not exist: {log_path}")
        return errors

    cleaned = pd.read_csv(cleaned_path, dtype={"trial_id": "string"})
    if list(cleaned.columns) != FINAL_COLUMNS:
        errors.append("Cleaned data columns do not exactly match the required schema.")
    if cleaned["source_file"].nunique() != 15:
        errors.append("Expected all 15 source files in cleaned data.")
    if cleaned["material_name"].nunique() != 5:
        errors.append("Expected all 5 material types in cleaned data.")
    essential_clean_columns = [
        "time_s",
        "force_N",
        "pressure_kPa",
        "signal_clean",
        "signal_baseline_corrected",
        "signal_smoothed",
    ]
    if cleaned[essential_clean_columns].isna().any().any():
        errors.append("Essential cleaned numeric columns still contain missing values.")
    return errors


def _print_summary(
    input_rows: int,
    cleaned_data: pd.DataFrame,
    cleaning_log: pd.DataFrame,
    output_path: Path,
) -> None:
    """Print a compact record of Step 3 cleaning actions."""
    missing_before_columns = [
        "missing_time_before",
        "missing_force_before",
        "missing_pressure_before",
        "missing_signal_before",
        "missing_temperature_before",
    ]
    total_missing_before = int(cleaning_log[missing_before_columns].sum().sum())
    final_missing = int(cleaning_log["final_missing_essential_values"].sum())
    print("\nStep 3 cleaning summary")
    print(f"- Input rows: {input_rows}")
    print(f"- Output rows: {len(cleaned_data)}")
    print(f"- Source files: {cleaned_data['source_file'].nunique()}")
    print(f"- Materials: {cleaned_data['material_name'].nunique()}")
    print(f"- Exact duplicates removed: {int(cleaning_log['exact_duplicates_removed'].sum())}")
    print(f"- Missing values handled: {total_missing_before - final_missing}")
    print(f"- Signal outliers flagged: {int(cleaning_log['signal_outlier_count'].sum())}")
    clipped = int(
        cleaning_log["negative_force_count"].sum()
        + cleaning_log["negative_pressure_count"].sum()
    )
    print(f"- Negative force/pressure values clipped: {clipped}")
    print(f"- Output file: {output_path}")


def main(project_root: Path | None = None) -> None:
    """Produce a cleaned, traceable Step 3 dataset and source-level audit log."""
    root = project_root or Path(__file__).resolve().parents[1]
    input_path = root / "data" / "processed" / "standardized_sensor_data.csv"
    cleaned_path = root / "data" / "processed" / "cleaned_sensor_data.csv"
    log_path = root / "data" / "processed" / "cleaning_log.csv"

    try:
        standardized = load_standardized_data(input_path)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    cleaning_log = create_cleaning_log(standardized)
    cleaned = add_raw_backup_columns(standardized)
    cleaned = cleaned.sort_values(SORT_COLUMNS, kind="stable", na_position="last")
    cleaned = remove_exact_duplicates(cleaned, cleaning_log)
    cleaned = handle_missing_values_by_file(cleaned, cleaning_log)
    cleaned = recalculate_pressure(cleaned, cleaning_log)
    cleaned = flag_and_correct_outliers(cleaned, cleaning_log)
    cleaned = apply_baseline_correction(cleaned, cleaning_log)
    cleaned = smooth_signal(cleaned)
    cleaned = add_cleaning_status(cleaned)
    cleaned = cleaned[FINAL_COLUMNS]
    final_log = finalize_cleaning_log(cleaned, cleaning_log)

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_path, index=False, lineterminator="\n")
    final_log.to_csv(log_path, index=False, lineterminator="\n")
    _print_summary(len(standardized), cleaned, final_log, cleaned_path)

    validation_errors = validate_cleaned_output(cleaned_path, log_path)
    if validation_errors:
        print("\nValidation failed:")
        for error in validation_errors:
            print(f"- {error}")
    else:
        print("\nValidation passed: cleaned output and cleaning log are complete.")


if __name__ == "__main__":
    main()
