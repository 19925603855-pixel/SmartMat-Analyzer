"""Calculate trial and material metrics from cleaned SmartMat sensor data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_INPUT_COLUMNS = [
    "material_name",
    "device_id",
    "trial_id",
    "source_file",
    "time_s",
    "force_N",
    "pressure_kPa",
    "signal",
    "signal_clean",
    "signal_baseline_corrected",
    "signal_smoothed",
    "signal_type",
    "temperature_C",
    "sensor_area_mm2",
    "nominal_thickness_um",
]

TRIAL_METRIC_COLUMNS = [
    "material_name",
    "device_id",
    "trial_id",
    "source_file",
    "n_rows",
    "max_pressure_kPa",
    "pressure_range_kPa",
    "signal_range",
    "sensitivity_overall",
    "sensitivity_low_pressure",
    "linearity_r2",
    "noise_level",
    "drift",
    "drift_abs",
    "response_time_s",
    "recovery_time_s",
    "hysteresis_area",
    "hysteresis_normalized",
    "repeatability_error",
    "snr",
    "data_quality_flags",
]

NUMERIC_METRICS = [
    "max_pressure_kPa",
    "pressure_range_kPa",
    "signal_range",
    "sensitivity_overall",
    "sensitivity_low_pressure",
    "linearity_r2",
    "noise_level",
    "drift",
    "drift_abs",
    "response_time_s",
    "recovery_time_s",
    "hysteresis_area",
    "hysteresis_normalized",
    "repeatability_error",
    "snr",
]

LOG_COLUMNS = ["source_file", "material_name", "metric_name", "status", "message"]

RANKING_COMPONENTS = {
    "sensitivity_low_pressure_mean": {
        "normalization": "higher",
        "weight": 0.25,
        "normalized": "normalized_sensitivity_low_pressure",
        "strength": "high low-pressure sensitivity",
        "weakness": "lower low-pressure sensitivity",
    },
    "sensitivity_overall_mean": {
        "normalization": "higher",
        "weight": 0.15,
        "normalized": "normalized_sensitivity_overall",
        "strength": "high overall sensitivity",
        "weakness": "lower overall sensitivity",
    },
    "linearity_r2_mean": {
        "normalization": "higher",
        "weight": 0.15,
        "normalized": "normalized_linearity_r2",
        "strength": "strong response linearity",
        "weakness": "lower response linearity",
    },
    "snr_mean": {
        "normalization": "higher",
        "weight": 0.10,
        "normalized": "normalized_snr",
        "strength": "strong signal-to-noise ratio",
        "weakness": "weaker signal-to-noise ratio",
    },
    "noise_level_mean": {
        "normalization": "lower",
        "weight": 0.10,
        "normalized": "normalized_noise_level_inverse",
        "strength": "low signal noise",
        "weakness": "higher signal noise",
    },
    "drift_abs_mean": {
        "normalization": "lower",
        "weight": 0.10,
        "normalized": "normalized_drift_abs_inverse",
        "strength": "low baseline drift",
        "weakness": "higher baseline drift",
    },
    "response_time_s_mean": {
        "normalization": "lower",
        "weight": 0.05,
        "normalized": "normalized_response_time_inverse",
        "strength": "fast response",
        "weakness": "slower response",
    },
    "hysteresis_normalized_mean": {
        "normalization": "lower",
        "weight": 0.05,
        "normalized": "normalized_hysteresis_inverse",
        "strength": "low hysteresis",
        "weakness": "higher hysteresis",
    },
    "repeatability_error_mean": {
        "normalization": "lower",
        "weight": 0.05,
        "normalized": "normalized_repeatability_inverse",
        "strength": "strong cycle repeatability",
        "weakness": "higher cycle variation",
    },
}


def log_metric(
    records: list[dict[str, str]],
    source_file: str,
    material_name: str,
    metric_name: str,
    status: str,
    message: str,
) -> None:
    """Append one transparent metric calculation log item."""
    records.append(
        {
            "source_file": source_file,
            "material_name": material_name,
            "metric_name": metric_name,
            "status": status,
            "message": message,
        }
    )


def load_cleaned_data(input_path: Path) -> pd.DataFrame:
    """Load cleaned Step 3 measurements without modifying the source file."""
    if not input_path.exists():
        raise FileNotFoundError(
            "Cleaned input data was not found. Run Step 3 first: "
            f"{input_path}"
        )
    data = pd.read_csv(input_path, dtype={"trial_id": "string"})
    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Cleaned input is missing required columns: {missing}")
    return data.copy()


def fit_linear_sensitivity(
    pressure: pd.Series, signal: pd.Series
) -> tuple[float, float]:
    """Return regression slope and R-squared for valid pressure-signal points."""
    valid = pd.DataFrame({"pressure": pressure, "signal": signal}).dropna()
    if len(valid) < 3 or valid["pressure"].nunique() < 2:
        return np.nan, np.nan
    x = valid["pressure"].to_numpy(dtype=float)
    y = valid["signal"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, deg=1)
    predicted = slope * x + intercept
    residual_sum = float(np.sum((y - predicted) ** 2))
    total_sum = float(np.sum((y - y.mean()) ** 2))
    r_squared = np.nan if total_sum == 0 else 1.0 - residual_sum / total_sum
    return float(slope), float(r_squared)


def calculate_noise_level(
    group: pd.DataFrame, logs: list[dict[str, str]]
) -> float:
    """Estimate baseline noise from near-zero-pressure observations."""
    source_file = str(group["source_file"].iloc[0])
    material_name = str(group["material_name"].iloc[0])
    rest_signal = group.loc[group["pressure_kPa"] <= 1.0, "signal_baseline_corrected"]
    if rest_signal.notna().sum() >= 20:
        log_metric(
            logs,
            source_file,
            material_name,
            "noise_level",
            "ok",
            "Calculated from pressure_kPa <= 1 kPa rest-region data.",
        )
        return float(rest_signal.std(ddof=1))

    pressure_cutoff = group["pressure_kPa"].quantile(0.05)
    fallback_signal = group.loc[
        group["pressure_kPa"] <= pressure_cutoff, "signal_baseline_corrected"
    ]
    if fallback_signal.notna().sum() >= 2:
        log_metric(
            logs,
            source_file,
            material_name,
            "noise_level",
            "fallback_used",
            "Used the lowest 5% pressure region due to insufficient points <= 1 kPa.",
        )
        return float(fallback_signal.std(ddof=1))
    log_metric(
        logs,
        source_file,
        material_name,
        "noise_level",
        "failed",
        "Insufficient baseline-region points to calculate signal noise.",
    )
    return np.nan


def calculate_drift(
    group: pd.DataFrame, logs: list[dict[str, str]]
) -> tuple[float, float]:
    """Estimate baseline drift from resting observations at the trial ends."""
    source_file = str(group["source_file"].iloc[0])
    material_name = str(group["material_name"].iloc[0])
    start_cutoff = group["time_s"].quantile(0.10)
    end_cutoff = group["time_s"].quantile(0.90)
    beginning = group.loc[
        (group["time_s"] <= start_cutoff) & (group["pressure_kPa"] <= 1.0),
        "signal_baseline_corrected",
    ]
    ending = group.loc[
        (group["time_s"] >= end_cutoff) & (group["pressure_kPa"] <= 1.0),
        "signal_baseline_corrected",
    ]
    if beginning.notna().sum() >= 10 and ending.notna().sum() >= 10:
        drift = float(ending.median() - beginning.median())
        log_metric(
            logs,
            source_file,
            material_name,
            "drift",
            "ok",
            "Compared rest-region medians in the first and last 10% of trial time.",
        )
        return drift, abs(drift)

    beginning = group.loc[
        group["time_s"] <= group["time_s"].quantile(0.05),
        "signal_baseline_corrected",
    ]
    ending = group.loc[
        group["time_s"] >= group["time_s"].quantile(0.95),
        "signal_baseline_corrected",
    ]
    if beginning.notna().any() and ending.notna().any():
        drift = float(ending.median() - beginning.median())
        log_metric(
            logs,
            source_file,
            material_name,
            "drift",
            "fallback_used",
            "Used first and last 5% of all time points due to insufficient rest-region data.",
        )
        return drift, abs(drift)
    log_metric(
        logs,
        source_file,
        material_name,
        "drift",
        "failed",
        "Insufficient observations to estimate trial drift.",
    )
    return np.nan, np.nan


def detect_loading_unloading_events(
    group: pd.DataFrame, logs: list[dict[str, str]]
) -> dict[str, int] | None:
    """Locate the first major pressure cycle for response and recovery timing."""
    source_file = str(group["source_file"].iloc[0])
    material_name = str(group["material_name"].iloc[0])
    pressure = group["pressure_kPa"].rolling(11, center=True, min_periods=1).median()
    max_pressure = float(pressure.max())
    above_half = pressure.to_numpy() >= 0.50 * max_pressure
    starts = np.flatnonzero(above_half & ~np.r_[False, above_half[:-1]])
    if len(starts) == 0:
        log_metric(
            logs,
            source_file,
            material_name,
            "event_detection",
            "failed",
            "No loading segment reached 50% of maximum pressure.",
        )
        return None

    first_half = int(starts[0])
    prior_rest = np.flatnonzero(pressure.to_numpy()[:first_half] <= 1.0)
    loading_start = int(prior_rest[-1]) if len(prior_rest) else 0
    following_below_half = np.flatnonzero(~above_half[first_half:])
    half_segment_end = (
        first_half + int(following_below_half[0])
        if len(following_below_half)
        else len(group) - 1
    )
    first_cycle_peak = float(pressure.iloc[loading_start : half_segment_end + 1].max())
    peak_index = int(
        pressure.iloc[loading_start : half_segment_end + 1].idxmax()
    )
    post_peak = pressure.iloc[peak_index + 1 :]
    unloading_candidates = post_peak[post_peak <= 0.95 * first_cycle_peak]
    if unloading_candidates.empty:
        log_metric(
            logs,
            source_file,
            material_name,
            "event_detection",
            "failed",
            "First pressure cycle did not yield a detectable unloading transition.",
        )
        return None
    unloading_start = int(unloading_candidates.index[0])
    next_major_start = int(starts[1]) if len(starts) > 1 else len(group) - 1
    log_metric(
        logs,
        source_file,
        material_name,
        "event_detection",
        "ok",
        "Detected first major loading and unloading event from smoothed pressure.",
    )
    return {
        "loading_start": loading_start,
        "unloading_start": unloading_start,
        "next_major_start": next_major_start,
    }


def calculate_response_time(
    group: pd.DataFrame,
    event: dict[str, int] | None,
    logs: list[dict[str, str]],
) -> tuple[float, float, float]:
    """Calculate first-event rise time and return baseline/peak for recovery."""
    source_file = str(group["source_file"].iloc[0])
    material_name = str(group["material_name"].iloc[0])
    if event is None:
        log_metric(
            logs,
            source_file,
            material_name,
            "response_time_s",
            "failed",
            "Response time unavailable because automatic event detection failed.",
        )
        return np.nan, np.nan, np.nan

    signal = group["signal_smoothed"]
    pre_loading = signal.iloc[: event["loading_start"] + 1]
    baseline_signal = float(pre_loading.median())
    event_signal = signal.iloc[event["loading_start"] : event["unloading_start"] + 1]
    peak_signal = float(event_signal.max())
    if not np.isfinite(baseline_signal) or peak_signal <= baseline_signal:
        log_metric(
            logs,
            source_file,
            material_name,
            "response_time_s",
            "failed",
            "First major event did not contain a positive signal rise.",
        )
        return np.nan, baseline_signal, peak_signal

    target_signal = baseline_signal + 0.90 * (peak_signal - baseline_signal)
    reached = event_signal[event_signal >= target_signal]
    if reached.empty:
        log_metric(
            logs,
            source_file,
            material_name,
            "response_time_s",
            "failed",
            "Signal did not reach 90% of its first-event peak during loading/holding.",
        )
        return np.nan, baseline_signal, peak_signal
    response_time = float(
        group.loc[reached.index[0], "time_s"]
        - group.loc[event["loading_start"], "time_s"]
    )
    log_metric(
        logs,
        source_file,
        material_name,
        "response_time_s",
        "ok",
        "Calculated 90% rise time during the first major loading event.",
    )
    return response_time, baseline_signal, peak_signal


def calculate_recovery_time(
    group: pd.DataFrame,
    event: dict[str, int] | None,
    baseline_signal: float,
    peak_signal: float,
    logs: list[dict[str, str]],
) -> float:
    """Calculate signal fall time toward baseline after first unloading."""
    source_file = str(group["source_file"].iloc[0])
    material_name = str(group["material_name"].iloc[0])
    if event is None or not np.isfinite(baseline_signal) or not np.isfinite(peak_signal):
        log_metric(
            logs,
            source_file,
            material_name,
            "recovery_time_s",
            "failed",
            "Recovery time unavailable because a usable loading event was not identified.",
        )
        return np.nan
    target_signal = baseline_signal + 0.10 * (peak_signal - baseline_signal)
    recovery_signal = group["signal_smoothed"].iloc[
        event["unloading_start"] : event["next_major_start"] + 1
    ]
    recovered = recovery_signal[recovery_signal <= target_signal]
    if recovered.empty:
        log_metric(
            logs,
            source_file,
            material_name,
            "recovery_time_s",
            "failed",
            "Signal did not recover to 10% of the first-event range before the next event.",
        )
        return np.nan
    recovery_time = float(
        group.loc[recovered.index[0], "time_s"]
        - group.loc[event["unloading_start"], "time_s"]
    )
    log_metric(
        logs,
        source_file,
        material_name,
        "recovery_time_s",
        "ok",
        "Calculated first-event recovery time to 10% above baseline.",
    )
    return recovery_time


def calculate_hysteresis(
    group: pd.DataFrame,
    pressure_range: float,
    signal_range: float,
    logs: list[dict[str, str]],
) -> tuple[float, float]:
    """Compare loading and unloading signal curves using pressure-bin medians."""
    source_file = str(group["source_file"].iloc[0])
    material_name = str(group["material_name"].iloc[0])
    pressure = group["pressure_kPa"].rolling(11, center=True, min_periods=1).median()
    pressure_change = pressure.diff()
    trend_threshold = max(0.02, pressure_range / 5000.0)
    loading = group.loc[(pressure_change > trend_threshold) & (pressure > 1.0)].copy()
    unloading = group.loc[(pressure_change < -trend_threshold) & (pressure > 1.0)].copy()
    if len(loading) < 20 or len(unloading) < 20:
        log_metric(
            logs,
            source_file,
            material_name,
            "hysteresis",
            "failed",
            "Insufficient loading or unloading observations for hysteresis estimation.",
        )
        return np.nan, np.nan

    common_low = max(float(loading["pressure_kPa"].min()), float(unloading["pressure_kPa"].min()))
    common_high = min(float(loading["pressure_kPa"].max()), float(unloading["pressure_kPa"].max()))
    if common_high <= common_low:
        log_metric(
            logs,
            source_file,
            material_name,
            "hysteresis",
            "failed",
            "Loading and unloading branches have no shared pressure interval.",
        )
        return np.nan, np.nan

    edges = np.linspace(common_low, common_high, 31)
    centers = (edges[:-1] + edges[1:]) / 2.0

    def binned_curve(branch: pd.DataFrame) -> np.ndarray:
        bins = pd.cut(branch["pressure_kPa"], bins=edges, include_lowest=True, labels=False)
        medians = branch.assign(_bin=bins).groupby("_bin", observed=True)[
            "signal_baseline_corrected"
        ].median()
        curve = np.full(30, np.nan)
        for index, value in medians.items():
            if pd.notna(index):
                curve[int(index)] = float(value)
        valid = np.flatnonzero(np.isfinite(curve))
        if len(valid) >= 2:
            curve = np.interp(np.arange(30), valid, curve[valid])
        return curve

    loading_curve = binned_curve(loading)
    unloading_curve = binned_curve(unloading)
    valid_curve = np.isfinite(loading_curve) & np.isfinite(unloading_curve)
    if valid_curve.sum() < 8 or pressure_range <= 0 or signal_range <= 0:
        log_metric(
            logs,
            source_file,
            material_name,
            "hysteresis",
            "failed",
            "Insufficient paired pressure bins or signal range for hysteresis estimation.",
        )
        return np.nan, np.nan
    area = float(
        np.trapezoid(
            np.abs(loading_curve[valid_curve] - unloading_curve[valid_curve]),
            centers[valid_curve],
        )
    )
    normalized = area / (pressure_range * signal_range)
    log_metric(
        logs,
        source_file,
        material_name,
        "hysteresis",
        "ok",
        "Integrated absolute loading-unloading difference over shared pressure bins.",
    )
    return area, float(normalized)


def calculate_repeatability(
    group: pd.DataFrame, logs: list[dict[str, str]]
) -> float:
    """Calculate peak-signal coefficient of variation over detected pressure cycles."""
    source_file = str(group["source_file"].iloc[0])
    material_name = str(group["material_name"].iloc[0])
    pressure = group["pressure_kPa"].rolling(11, center=True, min_periods=1).median()
    high_pressure = pressure.to_numpy() >= 0.50 * float(pressure.max())
    starts = np.flatnonzero(high_pressure & ~np.r_[False, high_pressure[:-1]])
    ends = np.flatnonzero(high_pressure & ~np.r_[high_pressure[1:], False])
    peak_signals = [
        float(group["signal_baseline_corrected"].iloc[start : end + 1].max())
        for start, end in zip(starts, ends)
    ]
    if len(peak_signals) < 3 or np.isclose(np.mean(peak_signals), 0.0):
        log_metric(
            logs,
            source_file,
            material_name,
            "repeatability_error",
            "failed",
            f"Detected {len(peak_signals)} usable pressure cycles; at least 3 are required.",
        )
        return np.nan
    repeatability = float(np.std(peak_signals, ddof=1) / abs(np.mean(peak_signals)))
    log_metric(
        logs,
        source_file,
        material_name,
        "repeatability_error",
        "ok",
        f"Calculated coefficient of variation from {len(peak_signals)} cycle peaks.",
    )
    return repeatability


def calculate_trial_metrics(
    group: pd.DataFrame, logs: list[dict[str, str]]
) -> dict[str, object]:
    """Calculate all engineering metrics for one cleaned source trial."""
    group = group.sort_values("time_s", kind="stable").reset_index(drop=True)
    source_file = str(group["source_file"].iloc[0])
    material_name = str(group["material_name"].iloc[0])
    flags: list[str] = []
    max_pressure = float(group["pressure_kPa"].max())
    pressure_range = float(group["pressure_kPa"].max() - group["pressure_kPa"].min())
    signal_range = float(
        group["signal_baseline_corrected"].max()
        - group["signal_baseline_corrected"].min()
    )

    sensitivity_overall, linearity_r2 = fit_linear_sensitivity(
        group["pressure_kPa"], group["signal_baseline_corrected"]
    )
    if np.isfinite(sensitivity_overall):
        log_metric(
            logs,
            source_file,
            material_name,
            "sensitivity_overall",
            "ok",
            "Fitted baseline-corrected signal against full pressure range.",
        )
        log_metric(
            logs,
            source_file,
            material_name,
            "linearity_r2",
            "ok",
            "Calculated R-squared from full-range linear regression.",
        )
    else:
        flags.append("insufficient_regression_points")
        log_metric(
            logs,
            source_file,
            material_name,
            "sensitivity_overall",
            "failed",
            "Insufficient valid points for full-range regression.",
        )
        log_metric(
            logs,
            source_file,
            material_name,
            "linearity_r2",
            "failed",
            "R-squared unavailable because full-range regression failed.",
        )

    low_pressure = group.loc[group["pressure_kPa"] <= 20.0]
    if len(low_pressure) >= 30 and low_pressure["pressure_kPa"].nunique() >= 2:
        sensitivity_low, _ = fit_linear_sensitivity(
            low_pressure["pressure_kPa"], low_pressure["signal_baseline_corrected"]
        )
        log_metric(
            logs,
            source_file,
            material_name,
            "sensitivity_low_pressure",
            "ok",
            "Fitted signal response using pressure_kPa <= 20 kPa.",
        )
    else:
        flags.append("insufficient_low_pressure_points")
        fallback = group.loc[group["pressure_kPa"] <= 30.0]
        sensitivity_low, _ = fit_linear_sensitivity(
            fallback["pressure_kPa"], fallback["signal_baseline_corrected"]
        )
        status = "fallback_used" if np.isfinite(sensitivity_low) else "failed"
        log_metric(
            logs,
            source_file,
            material_name,
            "sensitivity_low_pressure",
            status,
            "Used pressure_kPa <= 30 kPa due to insufficient points <= 20 kPa."
            if status == "fallback_used"
            else "Insufficient low-pressure points at both 20 kPa and 30 kPa limits.",
        )

    noise_level = calculate_noise_level(group, logs)
    drift, drift_abs = calculate_drift(group, logs)
    event = detect_loading_unloading_events(group, logs)
    if event is None:
        flags.append("event_detection_failed")
    response_time, baseline_signal, peak_signal = calculate_response_time(
        group, event, logs
    )
    recovery_time = calculate_recovery_time(
        group, event, baseline_signal, peak_signal, logs
    )
    if not np.isfinite(response_time) or not np.isfinite(recovery_time):
        flags.append("event_detection_failed")

    hysteresis_area, hysteresis_normalized = calculate_hysteresis(
        group, pressure_range, signal_range, logs
    )
    if not np.isfinite(hysteresis_normalized):
        flags.append("hysteresis_detection_failed")
    repeatability_error = calculate_repeatability(group, logs)
    if not np.isfinite(repeatability_error):
        flags.append("few_cycles_detected")

    if np.isfinite(noise_level) and noise_level > 0:
        snr = signal_range / noise_level
        log_metric(
            logs,
            source_file,
            material_name,
            "snr",
            "ok",
            "Calculated as signal range divided by rest-region noise level.",
        )
    else:
        snr = np.nan
        flags.append("noise_unavailable")
        log_metric(
            logs,
            source_file,
            material_name,
            "snr",
            "failed",
            "SNR unavailable because noise level is zero or not calculable.",
        )

    quality_flags = ";".join(dict.fromkeys(flags)) if flags else "ok"
    return {
        "material_name": material_name,
        "device_id": group["device_id"].iloc[0],
        "trial_id": group["trial_id"].iloc[0],
        "source_file": source_file,
        "n_rows": len(group),
        "max_pressure_kPa": max_pressure,
        "pressure_range_kPa": pressure_range,
        "signal_range": signal_range,
        "sensitivity_overall": sensitivity_overall,
        "sensitivity_low_pressure": sensitivity_low,
        "linearity_r2": linearity_r2,
        "noise_level": noise_level,
        "drift": drift,
        "drift_abs": drift_abs,
        "response_time_s": response_time,
        "recovery_time_s": recovery_time,
        "hysteresis_area": hysteresis_area,
        "hysteresis_normalized": hysteresis_normalized,
        "repeatability_error": repeatability_error,
        "snr": snr,
        "data_quality_flags": quality_flags,
    }


def aggregate_material_metrics(
    trial_metrics: pd.DataFrame, metric_log: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate calculated trial metrics by material with warning counts."""
    records: list[dict[str, object]] = []
    for material_name, group in trial_metrics.groupby("material_name", sort=True):
        record: dict[str, object] = {
            "material_name": material_name,
            "n_trials": int(len(group)),
            "n_successful_trials": int(group[NUMERIC_METRICS].notna().all(axis=1).sum()),
            "warning_count": int(
                (
                    (metric_log["material_name"] == material_name)
                    & (metric_log["status"] != "ok")
                ).sum()
            ),
        }
        for metric in NUMERIC_METRICS:
            record[f"{metric}_mean"] = float(group[metric].mean())
            record[f"{metric}_std"] = float(group[metric].std(ddof=1))
        records.append(record)
    return pd.DataFrame(records)


def normalize_metric(
    values: pd.Series,
    direction: str,
    metric_name: str,
    materials: pd.Series,
    logs: list[dict[str, str]],
) -> pd.Series:
    """Normalize a material metric to 0-1, assigning missing metrics zero."""
    numeric = pd.to_numeric(values, errors="coerce")
    normalized = pd.Series(0.0, index=numeric.index, dtype=float)
    finite = numeric.notna()
    for index in numeric.index[~finite]:
        log_metric(
            logs,
            "material_aggregation",
            str(materials.loc[index]),
            metric_name,
            "warning",
            "Missing material-level metric assigned a conservative normalized score of 0.",
        )
    if not finite.any():
        return normalized
    minimum = float(numeric[finite].min())
    maximum = float(numeric[finite].max())
    if np.isclose(minimum, maximum):
        normalized.loc[finite] = 0.5
        return normalized
    if direction == "higher":
        normalized.loc[finite] = (numeric.loc[finite] - minimum) / (maximum - minimum)
    else:
        normalized.loc[finite] = (maximum - numeric.loc[finite]) / (maximum - minimum)
    return normalized


def rank_materials(
    material_metrics: pd.DataFrame, logs: list[dict[str, str]]
) -> pd.DataFrame:
    """Apply the declared normalized weighted demo score across materials."""
    ranking = material_metrics.copy()
    contribution_columns: dict[str, str] = {}
    for metric_name, specification in RANKING_COMPONENTS.items():
        normalized_name = str(specification["normalized"])
        ranking[normalized_name] = normalize_metric(
            ranking[metric_name],
            str(specification["normalization"]),
            metric_name,
            ranking["material_name"],
            logs,
        )
        contribution_name = f"_contribution_{normalized_name}"
        ranking[contribution_name] = ranking[normalized_name] * float(
            specification["weight"]
        )
        contribution_columns[metric_name] = contribution_name

    ranking["final_score"] = sum(
        ranking[specification["normalized"]] * float(specification["weight"])
        for specification in RANKING_COMPONENTS.values()
    )
    strength: list[str] = []
    weakness: list[str] = []
    for _, row in ranking.iterrows():
        best_metric = max(
            RANKING_COMPONENTS,
            key=lambda metric: float(row[contribution_columns[metric]]),
        )
        weakest_metric = min(
            RANKING_COMPONENTS,
            key=lambda metric: float(row[contribution_columns[metric]]),
        )
        strength.append(str(RANKING_COMPONENTS[best_metric]["strength"]))
        weakness.append(str(RANKING_COMPONENTS[weakest_metric]["weakness"]))
    ranking["main_strength"] = strength
    ranking["main_weakness"] = weakness
    ranking = ranking.sort_values(
        ["final_score", "material_name"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))

    metric_display = [
        "sensitivity_low_pressure_mean",
        "sensitivity_overall_mean",
        "linearity_r2_mean",
        "snr_mean",
        "noise_level_mean",
        "drift_abs_mean",
        "response_time_s_mean",
        "hysteresis_normalized_mean",
        "repeatability_error_mean",
    ]
    normalized_display = [
        specification["normalized"] for specification in RANKING_COMPONENTS.values()
    ]
    return ranking[
        ["rank", "material_name", "final_score"]
        + metric_display
        + normalized_display
        + ["main_strength", "main_weakness"]
    ]


def write_metric_log(log_records: list[dict[str, str]], output_path: Path) -> pd.DataFrame:
    """Write detailed calculation decisions and warnings to a CSV log."""
    metric_log = pd.DataFrame(log_records, columns=LOG_COLUMNS)
    metric_log.to_csv(output_path, index=False, lineterminator="\n")
    return metric_log


def validate_outputs(
    trial_path: Path, material_path: Path, ranking_path: Path, log_path: Path
) -> list[str]:
    """Validate all requested Step 4 outputs and ranking constraints."""
    errors: list[str] = []
    for output_path in (trial_path, material_path, ranking_path, log_path):
        if not output_path.exists():
            errors.append(f"Required output does not exist: {output_path}")
    if errors:
        return errors
    trials = pd.read_csv(trial_path, dtype={"trial_id": "string"})
    materials = pd.read_csv(material_path)
    ranking = pd.read_csv(ranking_path)
    if len(trials) != 15:
        errors.append("Trial summary must contain 15 rows.")
    if len(materials) != 5:
        errors.append("Material summary must contain 5 rows.")
    if len(ranking) != 5:
        errors.append("Material ranking must contain 5 rows.")
    if not ranking["final_score"].between(0.0, 1.0).all():
        errors.append("Every final_score must be between 0 and 1.")
    if sorted(ranking["rank"].tolist()) != list(range(1, 6)):
        errors.append("Ranks must be unique integers from 1 through 5.")
    return errors


def main(project_root: Path | None = None) -> None:
    """Calculate Step 4 engineering metrics and synthetic-demo ranking tables."""
    root = project_root or Path(__file__).resolve().parents[1]
    input_path = root / "data" / "processed" / "cleaned_sensor_data.csv"
    outputs_directory = root / "outputs"
    trial_path = outputs_directory / "summary_metrics_by_trial.csv"
    material_path = outputs_directory / "summary_metrics_by_material.csv"
    ranking_path = outputs_directory / "material_ranking.csv"
    log_path = outputs_directory / "metric_calculation_log.csv"

    try:
        cleaned = load_cleaned_data(input_path)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    logs: list[dict[str, str]] = []
    trial_records = [
        calculate_trial_metrics(group, logs)
        for _, group in cleaned.groupby("source_file", sort=True)
    ]
    trial_metrics = pd.DataFrame(trial_records, columns=TRIAL_METRIC_COLUMNS)
    initial_log = pd.DataFrame(logs, columns=LOG_COLUMNS)
    material_metrics = aggregate_material_metrics(trial_metrics, initial_log)
    ranking = rank_materials(material_metrics, logs)

    outputs_directory.mkdir(parents=True, exist_ok=True)
    trial_metrics.to_csv(trial_path, index=False, lineterminator="\n")
    material_metrics.to_csv(material_path, index=False, lineterminator="\n")
    ranking.to_csv(ranking_path, index=False, lineterminator="\n")
    metric_log = write_metric_log(logs, log_path)

    validation_errors = validate_outputs(trial_path, material_path, ranking_path, log_path)
    warning_count = int((metric_log["status"] != "ok").sum())
    print("\nStep 4 metric calculation summary")
    print(f"- Trials processed: {len(trial_metrics)}")
    print(f"- Materials processed: {len(material_metrics)}")
    print(f"- Trial metrics: {trial_path}")
    print(f"- Material metrics: {material_path}")
    print(f"- Material ranking: {ranking_path}")
    print(f"- Calculation warnings/fallbacks: {warning_count}")
    print(f"- Best ranked material under synthetic demo score: {ranking.iloc[0]['material_name']}")
    print(f"- Worst ranked material under synthetic demo score: {ranking.iloc[-1]['material_name']}")
    if validation_errors:
        print("\nValidation failed:")
        for error in validation_errors:
            print(f"- {error}")
    else:
        print("\nValidation passed: all Step 4 output tables are complete.")


if __name__ == "__main__":
    main()
