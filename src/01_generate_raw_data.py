"""Generate synthetic raw instrument-like exports for SmartMat-Analyzer Step 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


RANDOM_SEED = 20260525
TRIALS_PER_MATERIAL = 3
OPERATORS = ("A. Lee", "R. Chen", "S. Patel")


@dataclass(frozen=True)
class MaterialConfig:
    name: str
    file_prefix: str
    device_prefix: str
    sensor_area_mm2: float
    nominal_thickness_um: int
    behavior_note: str
    baseline_voltage_v: float
    sensitivity: float
    noise_std_v: float
    drift_v_per_s: float
    delay_ms: int
    response_tau_s: float
    recovery_multiplier: float
    hysteresis_v: float
    spike_range: tuple[int, int]


MATERIALS = (
    MaterialConfig(
        name="PDMS-CNT",
        file_prefix="PDMS_CNT",
        device_prefix="PDMS_CNT",
        sensor_area_mm2=25.0,
        nominal_thickness_um=300,
        behavior_note="high sensitivity, high noise, occasional spikes",
        baseline_voltage_v=0.180,
        sensitivity=0.0180,
        noise_std_v=0.0200,
        drift_v_per_s=0.00030,
        delay_ms=35,
        response_tau_s=0.075,
        recovery_multiplier=1.15,
        hysteresis_v=0.018,
        spike_range=(5, 10),
    ),
    MaterialConfig(
        name="Ecoflex-Graphene",
        file_prefix="Ecoflex_Graphene",
        device_prefix="ECO_GRA",
        sensor_area_mm2=25.0,
        nominal_thickness_um=500,
        behavior_note="stable, low noise, good repeatability",
        baseline_voltage_v=0.210,
        sensitivity=0.0105,
        noise_std_v=0.0040,
        drift_v_per_s=0.00010,
        delay_ms=25,
        response_tau_s=0.055,
        recovery_multiplier=1.05,
        hysteresis_v=0.006,
        spike_range=(0, 1),
    ),
    MaterialConfig(
        name="Hydrogel-Ionic",
        file_prefix="Hydrogel_Ionic",
        device_prefix="HYD_ION",
        sensor_area_mm2=30.0,
        nominal_thickness_um=800,
        behavior_note="strong low-pressure response, drift, slow recovery",
        baseline_voltage_v=0.300,
        sensitivity=1.0,
        noise_std_v=0.0100,
        drift_v_per_s=0.00230,
        delay_ms=80,
        response_tau_s=0.160,
        recovery_multiplier=2.60,
        hysteresis_v=0.035,
        spike_range=(1, 3),
    ),
    MaterialConfig(
        name="Porous-Elastomer",
        file_prefix="Porous_Elastomer",
        device_prefix="POR_ELA",
        sensor_area_mm2=20.0,
        nominal_thickness_um=1000,
        behavior_note="high low-pressure sensitivity, nonlinear saturation",
        baseline_voltage_v=0.150,
        sensitivity=1.0,
        noise_std_v=0.0120,
        drift_v_per_s=0.00045,
        delay_ms=45,
        response_tau_s=0.090,
        recovery_multiplier=1.30,
        hysteresis_v=0.022,
        spike_range=(1, 3),
    ),
    MaterialConfig(
        name="MXene-PDMS",
        file_prefix="MXene_PDMS",
        device_prefix="MXN_PDMS",
        sensor_area_mm2=25.0,
        nominal_thickness_um=350,
        behavior_note="balanced response, moderate hysteresis and drift",
        baseline_voltage_v=0.200,
        sensitivity=0.0125,
        noise_std_v=0.0090,
        drift_v_per_s=0.00095,
        delay_ms=45,
        response_tau_s=0.085,
        recovery_multiplier=1.40,
        hysteresis_v=0.070,
        spike_range=(1, 3),
    ),
)

COLUMN_VARIANTS = (
    {
        "Time(ms)": "Time(ms)",
        "Force(N)": "Force(N)",
        "Voltage(V)": "Voltage(V)",
        "Temperature(C)": "Temperature(C)",
    },
    {
        "Time(ms)": "Timestamp_ms",
        "Force(N)": "Load_N",
        "Voltage(V)": "Sensor_Output_V",
        "Temperature(C)": "Temp_C",
    },
    {
        "Time(ms)": "t_ms",
        "Force(N)": "Applied_Force_N",
        "Voltage(V)": "V_out",
        "Temperature(C)": "Temp_C",
    },
)

TEXT_EXPORTS = {
    ("PDMS-CNT", 2),
    ("Hydrogel-Ionic", 3),
    ("MXene-PDMS", 3),
}


def generate_pressure_profile(
    sampling_rate_hz: int, duration_s: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Create repeated loading, holding, unloading, and resting pressure cycles."""
    time_s = np.arange(int(round(sampling_rate_hz * duration_s))) / sampling_rate_hz
    pressure_kpa = np.zeros(time_s.size, dtype=float)
    cycle_duration_s = 12.0
    peaks_kpa = rng.uniform(89.0, 100.0, int(np.ceil(duration_s / cycle_duration_s)))

    for cycle_index, peak_kpa in enumerate(peaks_kpa):
        start_s = cycle_index * cycle_duration_s
        local_s = time_s - start_s
        active = (local_s >= 0.0) & (local_s < cycle_duration_s)
        phase_s = local_s[active]
        cycle_pressure = np.zeros(phase_s.size, dtype=float)

        loading = (phase_s >= 1.1) & (phase_s < 4.2)
        holding = (phase_s >= 4.2) & (phase_s < 5.8)
        unloading = (phase_s >= 5.8) & (phase_s < 8.9)

        cycle_pressure[loading] = peak_kpa * (phase_s[loading] - 1.1) / 3.1
        cycle_pressure[holding] = peak_kpa + 0.30 * np.sin(
            2.0 * np.pi * (phase_s[holding] - 4.2) * 1.2
        )
        cycle_pressure[unloading] = peak_kpa * (
            1.0 - (phase_s[unloading] - 5.8) / 3.1
        )
        pressure_kpa[active] = cycle_pressure

    machine_variation = rng.normal(0.0, 0.075, time_s.size)
    return time_s, np.clip(pressure_kpa + machine_variation, 0.0, 100.0)


def _apply_delayed_dynamic_response(
    pressure_kpa: np.ndarray,
    sampling_rate_hz: int,
    config: MaterialConfig,
) -> np.ndarray:
    """Model sensor delay and slower relaxation during unloading."""
    delay_samples = max(1, int(round(config.delay_ms * sampling_rate_hz / 1000.0)))
    delayed_pressure = np.concatenate(
        [np.repeat(pressure_kpa[0], delay_samples), pressure_kpa[:-delay_samples]]
    )
    effective_pressure = np.empty_like(delayed_pressure)
    effective_pressure[0] = delayed_pressure[0]
    dt_s = 1.0 / sampling_rate_hz

    for index in range(1, delayed_pressure.size):
        relaxing = delayed_pressure[index] < effective_pressure[index - 1]
        tau_s = config.response_tau_s * (
            config.recovery_multiplier if relaxing else 1.0
        )
        alpha = 1.0 - np.exp(-dt_s / tau_s)
        effective_pressure[index] = effective_pressure[index - 1] + alpha * (
            delayed_pressure[index] - effective_pressure[index - 1]
        )

    return effective_pressure


def simulate_material_response(
    pressure_kpa: np.ndarray,
    time_s: np.ndarray,
    sampling_rate_hz: int,
    config: MaterialConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Convert applied pressure into a material-dependent ideal voltage response."""
    effective_pressure = _apply_delayed_dynamic_response(
        pressure_kpa, sampling_rate_hz, config
    )
    trial_scale = rng.normal(1.0, 0.025)

    if config.name == "Hydrogel-Ionic":
        response_v = 0.52 * (1.0 - np.exp(-effective_pressure / 10.0))
        response_v += 0.0038 * effective_pressure
    elif config.name == "Porous-Elastomer":
        response_v = 1.42 * (1.0 - np.exp(-effective_pressure / 25.0))
    else:
        response_v = config.sensitivity * effective_pressure

    response_v *= trial_scale
    pressure_change = np.gradient(pressure_kpa)
    unloading = pressure_change < -0.15
    loading = pressure_change > 0.15
    normalized_pressure = effective_pressure / 100.0
    hysteresis_v = config.hysteresis_v * normalized_pressure * (
        unloading.astype(float) - 0.20 * loading.astype(float)
    )

    baseline_v = config.baseline_voltage_v + rng.normal(0.0, 0.008)
    drift_scale = rng.normal(1.0, 0.12)
    drift_v = config.drift_v_per_s * drift_scale * time_s
    return baseline_v + response_v + hysteresis_v + drift_v


def add_instrument_noise(
    pressure_kpa: np.ndarray,
    voltage_v: np.ndarray,
    time_s: np.ndarray,
    config: MaterialConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add measurement noise to force, voltage, and ambient temperature channels."""
    force_n = pressure_kpa * config.sensor_area_mm2 / 1000.0
    force_n += rng.normal(0.0, 0.0025, pressure_kpa.size)
    force_n = np.clip(force_n, 0.0, None)

    random_walk_v = np.cumsum(rng.normal(0.0, config.noise_std_v / 80.0, voltage_v.size))
    measured_voltage_v = voltage_v + random_walk_v
    measured_voltage_v += rng.normal(0.0, config.noise_std_v, voltage_v.size)

    room_offset_c = rng.normal(0.0, 0.22)
    temperature_c = 23.4 + room_offset_c + 0.018 * time_s
    temperature_c += 0.11 * np.sin(2.0 * np.pi * time_s / 29.0)
    temperature_c += rng.normal(0.0, 0.025, time_s.size)
    return force_n, measured_voltage_v, temperature_c


def inject_raw_data_artifacts(
    records: pd.DataFrame,
    config: MaterialConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Introduce raw-export spikes, blank measurements, and repeated records."""
    result = records.copy()
    eligible = np.arange(50, len(result) - 50)
    spike_count = int(rng.integers(config.spike_range[0], config.spike_range[1] + 1))
    if spike_count:
        spike_rows = rng.choice(eligible, size=spike_count, replace=False)
        spike_sizes = rng.choice([-1.0, 1.0], spike_count) * rng.uniform(
            0.10, 0.34, spike_count
        )
        result.loc[spike_rows, "Voltage(V)"] += spike_sizes

    for column, low_count, high_count in (
        ("Force(N)", 2, 5),
        ("Voltage(V)", 3, 7),
        ("Temperature(C)", 1, 3),
    ):
        blank_rows = rng.choice(eligible, size=int(rng.integers(low_count, high_count + 1)), replace=False)
        result.loc[blank_rows, column] = np.nan

    result.loc[0, "Notes"] = "cyclic capture started"
    result.loc[len(result) - 1, "Notes"] = "capture completed"
    if rng.random() < 0.45:
        result.loc[int(rng.choice(eligible)), "Notes"] = "fixture check"

    duplicate_rows = rng.choice(eligible, size=int(rng.integers(2, 6)), replace=False)
    result["_record_order"] = np.arange(len(result), dtype=float)
    repeated = result.loc[duplicate_rows].copy()
    repeated["_record_order"] += 0.1
    result = pd.concat([result, repeated], ignore_index=True)
    result = result.sort_values("_record_order", kind="stable").drop(columns="_record_order")
    return result.reset_index(drop=True)


def save_raw_instrument_file(
    output_path: Path,
    records: pd.DataFrame,
    config: MaterialConfig,
    device_id: str,
    trial_number: int,
    sampling_rate_hz: int,
    column_variant: dict[str, str],
) -> None:
    """Save one deliberately imperfect, comment-prefixed instrument export."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header_lines = [
        "# Instrument: Demo Force-Voltage Tester",
        "# Export Software: FlexBench Capture v2.4",
        f"# Sampling Rate: {sampling_rate_hz} Hz",
        f"# Material: {config.name}",
        f"# Device ID: {device_id}",
        f"# Sensor Area: {config.sensor_area_mm2:.1f} mm^2",
        f"# Trial: {trial_number:02d}",
        "# Date: synthetic_demo",
        "# Note: synthetic raw instrument-like data, not experimental data",
    ]
    export_records = records.rename(columns=column_variant)
    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        output_file.write("\n".join(header_lines) + "\n")
        export_records.to_csv(
            output_file,
            index=False,
            float_format="%.6f",
            na_rep="",
            lineterminator="\n",
        )


def generate_metadata(metadata_rows: list[dict[str, Any]], metadata_path: Path) -> None:
    """Save metadata required to interpret force-based raw exports later."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_columns = [
        "material_name",
        "device_id",
        "trial_id",
        "sensor_area_mm2",
        "nominal_thickness_um",
        "signal_type",
        "raw_file_name",
        "notes",
    ]
    pd.DataFrame(metadata_rows, columns=metadata_columns).to_csv(
        metadata_path, index=False, lineterminator="\n"
    )


def main(project_root: Path | None = None) -> None:
    """Generate only Step 1 raw exports and their sensor metadata."""
    root = project_root or Path(__file__).resolve().parents[1]
    raw_directory = root / "data" / "raw_instrument_exports"
    metadata_path = root / "data" / "metadata" / "sensor_metadata.csv"
    raw_directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)
    metadata_rows: list[dict[str, Any]] = []

    for material_index, config in enumerate(MATERIALS):
        for trial_number in range(1, TRIALS_PER_MATERIAL + 1):
            sampling_rate_hz = int(rng.integers(98, 103))
            duration_s = float(rng.uniform(59.2, 60.8))
            time_s, pressure_kpa = generate_pressure_profile(
                sampling_rate_hz, duration_s, rng
            )
            voltage_v = simulate_material_response(
                pressure_kpa, time_s, sampling_rate_hz, config, rng
            )
            force_n, voltage_v, temperature_c = add_instrument_noise(
                pressure_kpa, voltage_v, time_s, config, rng
            )
            trial_id = f"{trial_number:02d}"
            device_id = f"{config.device_prefix}_{trial_number:02d}"
            records = pd.DataFrame(
                {
                    "Time(ms)": np.rint(time_s * 1000.0).astype(int),
                    "Force(N)": force_n,
                    "Voltage(V)": voltage_v,
                    "Temperature(C)": temperature_c,
                    "Device_ID": device_id,
                    "Trial_ID": trial_id,
                    "Operator": OPERATORS[(material_index + trial_number - 1) % len(OPERATORS)],
                    "Notes": "",
                }
            )
            records = inject_raw_data_artifacts(records, config, rng)
            extension = ".txt" if (config.name, trial_number) in TEXT_EXPORTS else ".csv"
            raw_file_name = f"{config.file_prefix}_trial_{trial_number:02d}{extension}"
            save_raw_instrument_file(
                raw_directory / raw_file_name,
                records,
                config,
                device_id,
                trial_number,
                sampling_rate_hz,
                COLUMN_VARIANTS[(material_index + trial_number - 1) % len(COLUMN_VARIANTS)],
            )
            metadata_rows.append(
                {
                    "material_name": config.name,
                    "device_id": device_id,
                    "trial_id": trial_id,
                    "sensor_area_mm2": config.sensor_area_mm2,
                    "nominal_thickness_um": config.nominal_thickness_um,
                    "signal_type": "voltage",
                    "raw_file_name": raw_file_name,
                    "notes": config.behavior_note,
                }
            )

    generate_metadata(metadata_rows, metadata_path)
    print(f"Generated {len(metadata_rows)} raw instrument exports in {raw_directory}")
    print(f"Generated metadata file at {metadata_path}")


if __name__ == "__main__":
    main()
