"""Create Step 5 figures and a portfolio report from existing SmartMat outputs only."""
from __future__ import annotations
import hashlib
from pathlib import Path
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    HAS_MATPLOTLIB = True
except ModuleNotFoundError:
    HAS_MATPLOTLIB = False
    plt = None
    FancyBboxPatch = None
    from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pandas as pd

FIGURE_NAMES = ["workflow_diagram.png", "pressure_response_curves.png", "pressure_response_binned_median.png", "time_series_response.png", "hysteresis_comparison.png", "material_ranking_bar.png", "metric_heatmap.png", "sensitivity_vs_stability.png", "trial_variability.png"]
PROTECTED_INPUTS = ["data/processed/standardized_sensor_data.csv", "data/processed/cleaned_sensor_data.csv", "data/processed/cleaning_log.csv", "outputs/summary_metrics_by_trial.csv", "outputs/summary_metrics_by_material.csv", "outputs/material_ranking.csv", "outputs/metric_calculation_log.csv"]
COLORS = {"PDMS-CNT": "#D1495B", "Ecoflex-Graphene": "#00798C", "Hydrogel-Ionic": "#E9A23B", "Porous-Elastomer": "#30638E", "MXene-PDMS": "#5C946E"}
HEATMAP_METRICS = [
    ("normalized_sensitivity_low_pressure", "Low-P Sens."),
    ("normalized_sensitivity_overall", "Overall Sens."),
    ("normalized_linearity_r2", "Linearity"),
    ("normalized_snr", "SNR"),
    ("normalized_noise_level_inverse", "Low Noise"),
    ("normalized_drift_abs_inverse", "Low Drift"),
    ("normalized_response_time_inverse", "Fast Response"),
    ("normalized_hysteresis_inverse", "Low Hysteresis"),
    ("normalized_repeatability_inverse", "Repeatability"),
]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs(root: Path) -> dict[str, pd.DataFrame]:
    paths = {"cleaned": root / "data" / "processed" / "cleaned_sensor_data.csv", "trial": root / "outputs" / "summary_metrics_by_trial.csv", "material": root / "outputs" / "summary_metrics_by_material.csv", "ranking": root / "outputs" / "material_ranking.csv", "metrics_log": root / "outputs" / "metric_calculation_log.csv"}
    for name, input_path in paths.items():
        if not input_path.exists():
            raise FileNotFoundError(f"Required Step 5 input is missing ({name}): {input_path}")
    data = {name: pd.read_csv(input_path) for name, input_path in paths.items()}
    cleaning_path = root / "data" / "processed" / "cleaning_log.csv"
    data["cleaning"] = pd.read_csv(cleaning_path) if cleaning_path.exists() else pd.DataFrame()
    return data


def ensure_output_dirs(root: Path) -> tuple[Path, Path]:
    outputs_dir = root / "outputs"; figures_dir = outputs_dir / "figures"; figures_dir.mkdir(parents=True, exist_ok=True); return outputs_dir, figures_dir


def apply_style() -> None:
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#374151", "axes.labelcolor": "#1f2937", "axes.titleweight": "bold", "axes.titlesize": 14, "font.size": 10, "legend.frameon": False, "xtick.color": "#374151", "ytick.color": "#374151"})


def finish(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); return path


def format_axes(ax: plt.Axes) -> None:
    ax.grid(True, color="#D7DEE7", linewidth=0.7, alpha=0.7); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def representative_trials(cleaned: pd.DataFrame) -> dict[str, pd.DataFrame]:
    chosen = {}
    for material, group in cleaned.groupby("material_name", sort=True):
        preferred = group[group["trial_id"].astype(str).str.zfill(2) == "01"]
        if preferred.empty: preferred = group[group["source_file"] == sorted(group["source_file"].unique())[0]]
        chosen[material] = preferred.sort_values("time_s", kind="stable")
    return chosen


def plot_workflow_diagram(figures_dir: Path) -> Path:
    path = figures_dir / "workflow_diagram.png"; fig, ax = plt.subplots(figsize=(15, 3.1)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    labels = ["Raw instrument\nexports", "Standardization", "Cleaning", "Metric\nextraction", "Material\nranking", "Portfolio\nreport"]; fills = ["#E9F1FA", "#E3ECF6", "#DDEDE2", "#DDE7F3", "#F4E8CE", "#ECE1F1"]; locations = np.linspace(0.02, 0.84, len(labels))
    for index, (label, x_value, fill) in enumerate(zip(labels, locations, fills)):
        ax.add_patch(FancyBboxPatch((x_value, 0.35), 0.14, 0.34, boxstyle="round,pad=0.012,rounding_size=0.022", linewidth=1.2, edgecolor="#284B63", facecolor=fill)); ax.text(x_value + 0.07, 0.52, label, ha="center", va="center", fontsize=10)
        if index < len(labels) - 1: ax.annotate("", xy=(locations[index + 1] - 0.008, 0.52), xytext=(x_value + 0.148, 0.52), arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#284B63"})
    ax.text(0.5, 0.89, "SmartMat-Analyzer Workflow", ha="center", fontsize=16, fontweight="bold", color="#1f2937"); ax.text(0.5, 0.16, "Synthetic instrument-like measurements transformed into traceable portfolio outputs", ha="center", fontsize=9.5, color="#566270")
    return finish(fig, path)


def plot_pressure_response_curves(cleaned: pd.DataFrame, figures_dir: Path) -> Path:
    path = figures_dir / "pressure_response_curves.png"; fig, ax = plt.subplots(figsize=(9.8, 6.3))
    for material, trial in representative_trials(cleaned).items():
        stride = max(1, len(trial) // 1500); ax.plot(trial["pressure_kPa"].iloc[::stride], trial["signal_smoothed"].iloc[::stride], color=COLORS.get(material, "#4B5563"), linewidth=1.45, alpha=0.92, label=material)
    format_axes(ax); ax.set_title("Representative Pressure-Response Curves"); ax.set_xlabel("Pressure (kPa)"); ax.set_ylabel("Baseline-corrected smoothed signal (V)"); ax.legend(ncol=2, loc="best"); ax.text(0.01, -0.16, "Trial 01 shown for each synthetic material; cyclic loops are retained.", transform=ax.transAxes, fontsize=9, color="#566270")
    return finish(fig, path)


def binned_median_curves(cleaned: pd.DataFrame, n_bins: int = 50) -> dict[str, pd.DataFrame]:
    """Return one uncluttered pressure-response curve per representative trial."""
    curves = {}
    edges = np.linspace(0.0, 100.0, n_bins + 1)
    for material, trial in representative_trials(cleaned).items():
        binned = trial.assign(
            pressure_bin=pd.cut(trial["pressure_kPa"], edges, include_lowest=True)
        )
        curve = (
            binned.groupby("pressure_bin", observed=True)
            .agg(pressure_kPa=("pressure_kPa", "median"), signal=("signal_smoothed", "median"))
            .dropna()
        )
        curves[material] = curve
    return curves


def plot_pressure_response_binned_median(cleaned: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot clean binned-median response curves for representative synthetic trials."""
    path = figures_dir / "pressure_response_binned_median.png"
    fig, ax = plt.subplots(figsize=(9.8, 6.3))
    for material, curve in binned_median_curves(cleaned).items():
        ax.plot(
            curve["pressure_kPa"],
            curve["signal"],
            color=COLORS.get(material, "#4B5563"),
            linewidth=2.2,
            label=material,
        )
    format_axes(ax)
    ax.set_title("Binned Median Pressure-Response Curves")
    ax.set_xlabel("Pressure (kPa)")
    ax.set_ylabel("Baseline-corrected smoothed signal (V)")
    ax.legend(loc="best")
    ax.text(
        0.01,
        -0.16,
        "Binned median curves from representative synthetic trials (trial 01).",
        transform=ax.transAxes,
        fontsize=9,
        color="#566270",
    )
    return finish(fig, path)


def plot_time_series_response(cleaned: pd.DataFrame, figures_dir: Path) -> Path:
    path = figures_dir / "time_series_response.png"; trials = representative_trials(cleaned); fig, axes = plt.subplots(len(trials), 1, figsize=(11, 12.2), sharex=True)
    for ax, (material, trial) in zip(axes, trials.items()):
        color = COLORS.get(material, "#4B5563"); ax.plot(trial["time_s"], trial["pressure_kPa"], color="#8793A1", linewidth=1.0); format_axes(ax); ax.set_ylabel("kPa", color="#697586"); ax.tick_params(axis="y", colors="#697586")
        twin = ax.twinx(); twin.plot(trial["time_s"], trial["signal_baseline_corrected"], color=color, linewidth=1.0); twin.set_ylabel("V", color=color); twin.tick_params(axis="y", colors=color); twin.spines["top"].set_visible(False); ax.text(0.012, 0.82, material, transform=ax.transAxes, color=color, fontweight="bold")
    axes[-1].set_xlabel("Time (s)"); fig.suptitle("Cyclic Pressure Input and Sensor Response", fontsize=15, fontweight="bold", y=0.997); fig.text(0.01, 0.008, "Gray trace: applied pressure; colored trace: baseline-corrected signal.", fontsize=9, color="#566270"); fig.tight_layout(rect=(0, 0.025, 1, 0.98)); return finish(fig, path)


def branch_curve(trial: pd.DataFrame, loading: bool) -> tuple[np.ndarray, np.ndarray]:
    pressure = trial["pressure_kPa"].rolling(11, center=True, min_periods=1).median(); trend = pressure.diff(); mask = trend > 0.02 if loading else trend < -0.02; branch = trial.loc[mask & (pressure > 1.0), ["pressure_kPa", "signal_baseline_corrected"]].copy()
    if branch.empty: return np.array([]), np.array([])
    edges = np.linspace(branch["pressure_kPa"].min(), branch["pressure_kPa"].max(), 28); branch["bin"] = pd.cut(branch["pressure_kPa"], edges, labels=False, include_lowest=True); medians = branch.groupby("bin", observed=True).median(numeric_only=True); return medians["pressure_kPa"].to_numpy(), medians["signal_baseline_corrected"].to_numpy()


def plot_hysteresis_comparison(cleaned: pd.DataFrame, figures_dir: Path) -> Path:
    path = figures_dir / "hysteresis_comparison.png"; trials = representative_trials(cleaned); preferred = [name for name in ["MXene-PDMS", "PDMS-CNT", "Porous-Elastomer"] if name in trials]; fig, axes = plt.subplots(1, len(preferred), figsize=(12, 4.1), sharex=True)
    for ax, material in zip(np.atleast_1d(axes), preferred):
        p_load, s_load = branch_curve(trials[material], True); p_unload, s_unload = branch_curve(trials[material], False); ax.plot(p_load, s_load, color="#D1495B", marker="o", markersize=2.7, linewidth=1.5, label="Loading"); ax.plot(p_unload, s_unload, color="#30638E", marker="o", markersize=2.7, linewidth=1.5, label="Unloading"); format_axes(ax); ax.set_title(material, fontsize=11, color=COLORS.get(material, "#374151")); ax.set_xlabel("Pressure (kPa)"); ax.set_ylabel("Signal (V)")
    axes[0].legend(loc="best"); fig.suptitle("Approximate Loading-Unloading Behavior", fontsize=14, fontweight="bold", y=1.04); fig.text(0.5, -0.03, "Branches inferred from pressure trend in trial 01; for visualization only.", ha="center", fontsize=9, color="#566270"); fig.tight_layout(); return finish(fig, path)


def plot_material_ranking(ranking: pd.DataFrame, figures_dir: Path) -> Path:
    path = figures_dir / "material_ranking_bar.png"; ordered = ranking.sort_values("rank", kind="stable"); fig, ax = plt.subplots(figsize=(9.5, 5.7)); bars = ax.bar(ordered["material_name"], ordered["final_score"], color=[COLORS.get(name, "#527A93") for name in ordered["material_name"]], width=0.68)
    for bar, score in zip(bars, ordered["final_score"]): ax.text(bar.get_x() + bar.get_width() / 2, score + 0.013, f"{score:.3f}", ha="center", va="bottom", fontsize=10)
    format_axes(ax); ax.set_title("Material Ranking Under Synthetic Demo Scoring"); ax.set_ylabel("Weighted normalized score"); ax.set_xlabel("Material"); ax.set_ylim(0, min(1, ordered["final_score"].max() + 0.14)); ax.tick_params(axis="x", rotation=18); ax.text(0.01, -0.22, "Defined weights and synthetic data; not an experimental conclusion.", transform=ax.transAxes, fontsize=9, color="#566270"); return finish(fig, path)


def plot_metric_heatmap_readable(ranking: pd.DataFrame, figures_dir: Path) -> Path:
    path = figures_dir / "metric_heatmap.png"; columns = [name for name, _ in HEATMAP_METRICS if name in ranking.columns]
    if not columns: raise ValueError("No normalized ranking columns available for metric heatmap.")
    labels = [label for name, label in HEATMAP_METRICS if name in columns]
    ordered = ranking.sort_values("rank", kind="stable"); values = ordered[columns].to_numpy(float); fig, ax = plt.subplots(figsize=(12.2, 5.1)); image = ax.imshow(values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1); ax.set_xticks(range(len(labels)), labels=labels, fontsize=9); ax.set_yticks(range(len(ordered)), labels=ordered["material_name"])
    for row in range(values.shape[0]):
        for col in range(values.shape[1]): ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center", fontsize=8, color="white" if values[row, col] > 0.58 else "#1f2937")
    ax.set_title("Normalized Metric Profile by Material", pad=12); fig.colorbar(image, ax=ax, fraction=0.026, pad=0.02, label="Normalized score (higher is better)"); fig.tight_layout(); return finish(fig, path)


def plot_sensitivity_vs_stability(material: pd.DataFrame, figures_dir: Path) -> Path:
    path = figures_dir / "sensitivity_vs_stability.png"; fig, ax = plt.subplots(figsize=(8.8, 6))
    for _, row in material.iterrows():
        name = row["material_name"]; ax.scatter(row["noise_level_mean"], row["sensitivity_low_pressure_mean"], s=92, color=COLORS.get(name, "#527A93"), edgecolor="white", zorder=3); ax.annotate(name, (row["noise_level_mean"], row["sensitivity_low_pressure_mean"]), textcoords="offset points", xytext=(6, 6), fontsize=9)
    format_axes(ax); ax.set_title("Low-Pressure Sensitivity vs. Signal Noise"); ax.set_xlabel("Rest-region noise level (V; lower is more stable)"); ax.set_ylabel("Low-pressure sensitivity (V/kPa)"); ax.text(0.01, -0.15, "Three-trial material means from synthetic demo data.", transform=ax.transAxes, fontsize=9, color="#566270"); return finish(fig, path)


def plot_trial_variability_categorical(trials: pd.DataFrame, figures_dir: Path) -> Path:
    path = figures_dir / "trial_variability.png"; materials = sorted(trials["material_name"].unique()); fig, ax = plt.subplots(figsize=(10, 5.8))
    for index, name in enumerate(materials):
        values = trials.loc[trials["material_name"] == name, "sensitivity_low_pressure"].to_numpy(float); offsets = np.linspace(-0.12, 0.12, len(values)); color = COLORS.get(name, "#527A93"); ax.scatter(index + offsets, values, s=58, color=color, zorder=3, alpha=0.9); ax.plot([index - 0.18, index + 0.18], [values.mean(), values.mean()], color=color, linewidth=2.6)
    format_axes(ax); ax.set_title("Trial-to-Trial Variability in Low-Pressure Sensitivity"); ax.set_ylabel("Low-pressure sensitivity (V/kPa)"); ax.set_xlabel("Material"); ax.set_xlim(-0.5, len(materials) - 0.5); ax.set_xticks(range(len(materials)), labels=materials, rotation=18); ax.text(0.01, -0.2, "Points are individual trials; horizontal marks are material means.", transform=ax.transAxes, fontsize=9, color="#566270"); return finish(fig, path)



def _pil_font(size: int, bold: bool = False):
    """Load a readable system font for the no-matplotlib runtime fallback."""
    font_name = "arialbd.ttf" if bold else "arial.ttf"
    font_path = Path("C:/Windows/Fonts") / font_name
    return ImageFont.truetype(str(font_path), size) if font_path.exists() else ImageFont.load_default()


def _pil_canvas(title: str, width: int = 1800, height: int = 1120):
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 35), title, fill="#1f2937", font=_pil_font(38, True))
    return image, draw


def _pil_axes(draw, box, xlabel: str, ylabel: str, xlim, ylim):
    left, top, right, bottom = box
    for fraction in np.linspace(0, 1, 6):
        y = bottom - fraction * (bottom - top)
        draw.line((left, y, right, y), fill="#DFE5EC", width=2)
        value = ylim[0] + fraction * (ylim[1] - ylim[0])
        draw.text((left - 74, y - 12), f"{value:.0f}" if abs(value) >= 10 else f"{value:.2f}", fill="#4B5563", font=_pil_font(19))
    draw.line((left, top, left, bottom), fill="#374151", width=3)
    draw.line((left, bottom, right, bottom), fill="#374151", width=3)
    for fraction in np.linspace(0, 1, 6):
        x = left + fraction * (right - left)
        value = xlim[0] + fraction * (xlim[1] - xlim[0])
        draw.text((x - 23, bottom + 10), f"{value:.0f}" if abs(value) >= 10 else f"{value:.2f}", fill="#4B5563", font=_pil_font(19))
    draw.text(((left + right) // 2 - 80, bottom + 55), xlabel, fill="#1f2937", font=_pil_font(23))
    draw.text((20, top - 42), ylabel, fill="#1f2937", font=_pil_font(23))
    def project(x, y):
        px = left + (np.asarray(x) - xlim[0]) / max(xlim[1] - xlim[0], 1e-12) * (right - left)
        py = bottom - (np.asarray(y) - ylim[0]) / max(ylim[1] - ylim[0], 1e-12) * (bottom - top)
        return list(zip(px.astype(int), py.astype(int)))
    return project


def _pil_polyline(draw, points, color: str, width: int = 4):
    if len(points) >= 2:
        draw.line(points, fill=color, width=width, joint="curve")


def generate_figures_fallback(data: dict[str, pd.DataFrame], figures_dir: Path) -> list[Path]:
    """Render real PNG plots with Pillow when matplotlib is unavailable locally."""
    paths = []
    trials = representative_trials(data["cleaned"])
    image, draw = _pil_canvas("SmartMat-Analyzer Workflow", 2400, 520)
    labels = ["Raw instrument\nexports", "Standardization", "Cleaning", "Metric\nextraction", "Material\nranking", "Portfolio\nreport"]
    fills = ["#E9F1FA", "#E3ECF6", "#DDEDE2", "#DDE7F3", "#F4E8CE", "#ECE1F1"]
    for i, label in enumerate(labels):
        x = 55 + i * 390; draw.rounded_rectangle((x, 175, x + 285, 325), radius=18, fill=fills[i], outline="#284B63", width=3)
        lines = label.split("\n");
        for n, text in enumerate(lines): draw.text((x + 30, 218 + n * 34), text, fill="#1f2937", font=_pil_font(27, True))
        if i < 5: draw.line((x + 302, 250, x + 368, 250), fill="#284B63", width=5); draw.polygon([(x + 368, 250), (x + 345, 237), (x + 345, 263)], fill="#284B63")
    draw.text((640, 395), "Synthetic instrument-like data to traceable portfolio outputs", fill="#566270", font=_pil_font(27))
    out = figures_dir / "workflow_diagram.png"; image.save(out, dpi=(300, 300)); paths.append(out)

    image, draw = _pil_canvas("Representative Pressure-Response Curves")
    y_values = np.concatenate([trial["signal_smoothed"].to_numpy() for trial in trials.values()]); project = _pil_axes(draw, (150, 130, 1280, 940), "Pressure (kPa)", "Signal (V)", (0, 102), (float(y_values.min()), float(y_values.max())))
    for index, (material, trial) in enumerate(trials.items()):
        stride = max(1, len(trial) // 1100); _pil_polyline(draw, project(trial["pressure_kPa"].iloc[::stride], trial["signal_smoothed"].iloc[::stride]), COLORS.get(material, "#374151"), 4); draw.line((1350, 190 + index * 42, 1400, 190 + index * 42), fill=COLORS[material], width=5); draw.text((1420, 175 + index * 42), material, fill="#374151", font=_pil_font(21))
    out = figures_dir / "pressure_response_curves.png"; image.save(out, dpi=(300, 300)); paths.append(out)

    image, draw = _pil_canvas("Binned Median Pressure-Response Curves")
    curves = binned_median_curves(data["cleaned"])
    curve_y = np.concatenate([curve["signal"].to_numpy() for curve in curves.values()])
    project = _pil_axes(draw, (150, 130, 1280, 940), "Pressure (kPa)", "Signal (V)", (0, 102), (float(curve_y.min()), float(curve_y.max())))
    for index, (material, curve) in enumerate(curves.items()):
        _pil_polyline(draw, project(curve["pressure_kPa"], curve["signal"]), COLORS.get(material, "#374151"), 6)
        draw.line((1350, 190 + index * 42, 1400, 190 + index * 42), fill=COLORS[material], width=6)
        draw.text((1420, 175 + index * 42), material, fill="#374151", font=_pil_font(21))
    draw.text((150, 1050), "Binned median curves from representative synthetic trials (trial 01).", fill="#566270", font=_pil_font(22))
    out = figures_dir / "pressure_response_binned_median.png"; image.save(out, dpi=(300, 300)); paths.append(out)

    image, draw = _pil_canvas("Cyclic Pressure Input and Sensor Response", 1900, 1800)
    for i, (material, trial) in enumerate(trials.items()):
        top = 115 + i * 310; bottom = top + 230; left, right = 165, 1730; tmax = float(trial["time_s"].max()); sig = trial["signal_baseline_corrected"]; pressure_project = _pil_axes(draw, (left, top, right, bottom), "" if i < 4 else "Time (s)", "kPa", (0, tmax), (0, 105)); signal_project = lambda x, y, top=top, bottom=bottom, tmax=tmax, lo=float(sig.min()), hi=float(sig.max()): list(zip((left + np.asarray(x) / tmax * (right-left)).astype(int), (bottom - (np.asarray(y)-lo) / max(hi-lo, 1e-12) * (bottom-top)).astype(int)))
        _pil_polyline(draw, pressure_project(trial["time_s"].iloc[::3], trial["pressure_kPa"].iloc[::3]), "#A0A9B4", 3); _pil_polyline(draw, signal_project(trial["time_s"].iloc[::3], sig.iloc[::3]), COLORS[material], 3); draw.text((left + 15, top + 12), material, fill=COLORS[material], font=_pil_font(22, True))
    out = figures_dir / "time_series_response.png"; image.save(out, dpi=(300, 300)); paths.append(out)

    image, draw = _pil_canvas("Approximate Loading-Unloading Behavior", 1900, 690); show = [name for name in ["MXene-PDMS", "PDMS-CNT", "Porous-Elastomer"] if name in trials]
    for i, name in enumerate(show):
        left, right = 90 + i * 610, 570 + i * 610; trial = trials[name]; p1, s1 = branch_curve(trial, True); p2, s2 = branch_curve(trial, False); all_s = np.r_[s1, s2]; project = _pil_axes(draw, (left, 140, right, 550), "kPa", "V", (0, 102), (float(all_s.min()), float(all_s.max()))); _pil_polyline(draw, project(p1, s1), "#D1495B", 5); _pil_polyline(draw, project(p2, s2), "#30638E", 5); draw.text((left + 120, 98), name, fill=COLORS[name], font=_pil_font(22, True))
    out = figures_dir / "hysteresis_comparison.png"; image.save(out, dpi=(300, 300)); paths.append(out)

    ordered = data["ranking"].sort_values("rank"); image, draw = _pil_canvas("Material Ranking Under Synthetic Demo Scoring")
    baseline, top, left, step = 895, 155, 185, 278
    for i, (_, row) in enumerate(ordered.iterrows()):
        x = left + i * step; height = int(float(row["final_score"]) * 650); draw.rectangle((x, baseline-height, x+176, baseline), fill=COLORS.get(row["material_name"], "#527A93")); draw.text((x+45, baseline-height-38), f"{row['final_score']:.3f}", fill="#1f2937", font=_pil_font(22, True)); draw.text((x, baseline+20), row["material_name"], fill="#374151", font=_pil_font(18))
    draw.line((130, baseline, 1660, baseline), fill="#374151", width=3); draw.text((90, 930), "Synthetic demo score only; not an experimental conclusion.", fill="#566270", font=_pil_font(22)); out = figures_dir / "material_ranking_bar.png"; image.save(out, dpi=(300, 300)); paths.append(out)

    columns = [column for column, _ in HEATMAP_METRICS if column in data["ranking"].columns]; labels = [label for column, label in HEATMAP_METRICS if column in columns]; values = ordered[columns].to_numpy(float); image, draw = _pil_canvas("Normalized Metric Profile by Material", 2300, 820); x0, y0, cw, ch = 400, 190, 195, 92
    for c, label in enumerate(labels): draw.text((x0+c*cw+30, 120), label, fill="#374151", font=_pil_font(18, True))
    for r, name in enumerate(ordered["material_name"]):
        draw.text((50, y0+r*ch+30), name, fill="#374151", font=_pil_font(22, True))
        for c, value in enumerate(values[r]):
            level = int(245 - value * 125); fill = (level, min(250, level+30), 210); draw.rectangle((x0+c*cw, y0+r*ch, x0+(c+1)*cw-4, y0+(r+1)*ch-4), fill=fill); draw.text((x0+c*cw+72, y0+r*ch+30), f"{value:.2f}", fill="#102A43", font=_pil_font(20, True))
    out = figures_dir / "metric_heatmap.png"; image.save(out, dpi=(300, 300)); paths.append(out)

    image, draw = _pil_canvas("Low-Pressure Sensitivity vs. Signal Noise"); material = data["material"]; xlim = (0, float(material["noise_level_mean"].max()) * 1.13); ylim = (0, float(material["sensitivity_low_pressure_mean"].max()) * 1.16); project = _pil_axes(draw, (145, 130, 1650, 930), "Rest-region noise level (V)", "Sensitivity (V/kPa)", xlim, ylim)
    for _, row in material.iterrows():
        x, y = project([row["noise_level_mean"]], [row["sensitivity_low_pressure_mean"]])[0]; draw.ellipse((x-12, y-12, x+12, y+12), fill=COLORS[row["material_name"]], outline="white", width=2); draw.text((x+17, y-30), row["material_name"], fill="#374151", font=_pil_font(22))
    out = figures_dir / "sensitivity_vs_stability.png"; image.save(out, dpi=(300, 300)); paths.append(out)

    image, draw = _pil_canvas("Trial-to-Trial Variability in Low-Pressure Sensitivity"); trial_metrics = data["trial"]; materials = sorted(trial_metrics["material_name"].unique()); ymax = float(trial_metrics["sensitivity_low_pressure"].max()) * 1.18
    left, top, right, bottom = 145, 130, 1650, 900
    for fraction in np.linspace(0, 1, 6):
        y = bottom - fraction * (bottom - top); value = fraction * ymax
        draw.line((left, y, right, y), fill="#DFE5EC", width=2); draw.text((left - 94, y - 12), f"{value:.3f}", fill="#4B5563", font=_pil_font(19))
    draw.line((left, top, left, bottom), fill="#374151", width=3); draw.line((left, bottom, right, bottom), fill="#374151", width=3)
    draw.text((20, top - 42), "Sensitivity (V/kPa)", fill="#1f2937", font=_pil_font(23)); draw.text((760, bottom + 72), "Material", fill="#1f2937", font=_pil_font(23))
    x_positions = np.linspace(left + 145, right - 145, len(materials))
    def variability_point(material_index, value):
        return int(x_positions[material_index]), int(bottom - value / ymax * (bottom - top))
    for i, name in enumerate(materials):
        vals = trial_metrics.loc[trial_metrics["material_name"] == name, "sensitivity_low_pressure"].to_numpy(); offsets = np.linspace(-20, 20, len(vals))
        for offset, value in zip(offsets, vals):
            x, y = variability_point(i, value); x += int(offset); draw.ellipse((x-10, y-10, x+10, y+10), fill=COLORS[name])
        mean_x, mean_y = variability_point(i, vals.mean()); draw.line((mean_x-38, mean_y, mean_x+38, mean_y), fill=COLORS[name], width=5); draw.text((mean_x-80, bottom+24), name, fill="#374151", font=_pil_font(18))
    out = figures_dir / "trial_variability.png"; image.save(out, dpi=(300, 300)); paths.append(out)
    return paths


def ranking_table(ranking: pd.DataFrame) -> str:
    lines = ["| Rank | Material | Final score | Main strength | Main weakness |", "|---:|---|---:|---|---|"]
    for _, row in ranking.sort_values("rank").iterrows(): lines.append(f"| {int(row['rank'])} | {row['material_name']} | {row['final_score']:.3f} | {row['main_strength']} | {row['main_weakness']} |")
    return "\n".join(lines)


def cleaning_summary(log: pd.DataFrame) -> str:
    if log.empty: return "The Step 3 cleaning log was not available when this report was generated."
    before = int(log["rows_before"].sum()); after = int(log["rows_after"].sum()); duplicates = int(log["exact_duplicates_removed"].sum()); handled = int(log[["missing_time_before", "missing_force_before", "missing_pressure_before", "missing_signal_before", "missing_temperature_before"]].sum().sum() - log["final_missing_essential_values"].sum()); spikes = int(log["signal_outlier_count"].sum())
    return f"Step 3 reduced **{before:,}** standardized rows to **{after:,}** cleaned rows by removing **{duplicates}** exact duplicates. It handled **{handled}** missing measurement entries through within-trial interpolation, temperature filling, or pressure recalculation and flagged/corrected **{spikes}** extreme signal spikes. Raw backup channels remain available for traceability, while baseline-corrected and lightly smoothed signal channels support metric extraction."


def generate_final_report(data: dict[str, pd.DataFrame], report_path: Path) -> None:
    ranking = data["ranking"].sort_values("rank"); top, second, third, last = ranking.iloc[0], ranking.iloc[1], ranking.iloc[2], ranking.iloc[-1]
    report = f'''# SmartMat-Analyzer Final Report

## 1. Project Overview

SmartMat-Analyzer is a portfolio project demonstrating a realistic data pipeline for flexible pressure sensor materials. It uses **synthetic raw instrument-like data, not experimental data**. The goal is to show how messy raw sensor testing exports can be transformed into standardized, cleaned, metric-based material performance summaries. The pipeline is structured so future real experimental exports could replace the synthetic raw inputs.

## 2. Why This Project Matters

Flexible pressure sensors are relevant to electronic skin, soft robotics, wearable devices, intelligent hardware, and human-machine interfaces. The portfolio value here is a reproducible workflow for raw data handling, metadata integration, unit conversion, cleaning traceability, engineering metric extraction, material ranking, and Python automation. This project does not claim a new sensor or scientific discovery.

## 3. Data Source

The synthetic dataset contains five material categories and three cyclic-loading trials per category, giving 15 instrument-like raw files:

- PDMS-CNT
- Ecoflex-Graphene
- Hydrogel-Ionic
- Porous-Elastomer
- MXene-PDMS

Synthetic imperfections include noise, drift, missing values, duplicate rows, spikes, inconsistent column names, and instrument metadata headers.

## 4. Pipeline Workflow

![SmartMat-Analyzer workflow](figures/workflow_diagram.png)

1. Raw instrument-like data generation
2. Standardization and metadata-based unit conversion
3. Traceable data cleaning
4. Engineering metric calculation and demo ranking
5. Visualization and portfolio reporting

## 5. Cleaning Summary

{cleaning_summary(data['cleaning'])}

## 6. Performance Metrics

| Metric | Meaning |
|---|---|
| sensitivity_overall | Signal-pressure slope over the full pressure range. |
| sensitivity_low_pressure | Signal-pressure slope below 20 kPa. |
| linearity_r2 | Agreement with a full-range linear response model. |
| noise_level | Rest-region signal variation near zero pressure. |
| drift_abs | Magnitude of baseline change through a trial. |
| response_time_s | Approximate time to reach 90% of first-event response. |
| recovery_time_s | Approximate time to recover to 10% above baseline. |
| hysteresis_normalized | Scaled loading-unloading response difference. |
| repeatability_error | Cycle-peak coefficient of variation. |
| snr | Signal range relative to rest-region noise. |

## 7. Results

### Pressure-Response Curves

![Pressure response curves](figures/pressure_response_curves.png)

### Cleaner Binned-Median Pressure Response

![Binned median pressure response](figures/pressure_response_binned_median.png)

### Cyclic Time-Series Response

![Time-series response](figures/time_series_response.png)

In this synthetic demonstration, the gray trace represents applied pressure input and the colored trace represents baseline-corrected sensor response. The two traces use different vertical scales so loading cycles and sensor output can be compared clearly.

### Hysteresis Comparison

![Hysteresis comparison](figures/hysteresis_comparison.png)

### Ranking Under the Synthetic Demo Score

![Material ranking](figures/material_ranking_bar.png)

### Normalized Metric Comparison

![Metric heatmap](figures/metric_heatmap.png)

### Sensitivity-Stability Trade-off

![Sensitivity versus stability](figures/sensitivity_vs_stability.png)

### Trial Variability

![Trial variability](figures/trial_variability.png)

## 8. Material Ranking

{ranking_table(ranking)}

**Caution:** This ranking is based on synthetic demo scoring and a manually defined weighting system. These results are not experimental conclusions.

## 9. Interpretation

Under this synthetic scoring system, **{top['material_name']}** ranks first (score **{top['final_score']:.3f}**) with {top['main_strength']}. **{second['material_name']}** ranks second, showing {second['main_strength']} but also {second['main_weakness']}. **{third['material_name']}** is supported by {third['main_strength']}. The lowest-scoring material, **{last['material_name']}**, is constrained by {last['main_weakness']} under the chosen metrics and weights.

## 10. Limitations

- Synthetic dataset, not experimental sensor measurements
- Simplified representations of material behavior
- Manually defined ranking weights
- No real sensor fabrication or external validation
- Approximate automated event detection and hysteresis estimation

## 11. Future Work

- Replace synthetic inputs with real experimental sensor data
- Add COMSOL or FEA simulated data
- Train an ML surrogate model for sensor design
- Integrate inverse design objectives
- Improve event detection and cycle segmentation
- Package the pipeline as a reusable CLI tool
'''
    report_path.write_text(report, encoding="utf-8")


def update_readme(readme_path: Path) -> None:
    readme = '''# SmartMat-Analyzer

A reproducible Python pipeline for transforming raw flexible pressure sensor testing exports into cleaned data, engineering metrics, material ranking, and portfolio-ready reports.

> **Disclaimer:** This project uses synthetic raw instrument-like data for demonstration. It is not based on real experimental measurements. The goal is to demonstrate a reproducible materials data pipeline, not to claim real material performance.

## Workflow

**Raw exports -> Standardization -> Cleaning -> Metrics -> Visualization -> Report**

![Workflow diagram](outputs/figures/workflow_diagram.png)

## Quickstart

    pip install -r requirements.txt
    python run_step1_generate_raw_data.py
    python run_step2_standardize_raw_data.py
    python run_step3_clean_standardized_data.py
    python run_step4_calculate_metrics.py
    python run_step5_generate_visuals_and_report.py

Step 5 visualization requires matplotlib in addition to pandas and numpy.

## Project Structure

    SmartMat-Analyzer/
    |-- data/
    |   |-- raw_instrument_exports/   # 15 synthetic raw trials
    |   |-- metadata/                 # Sensor/device metadata
    |   +-- processed/                # Standardized and cleaned datasets
    |-- outputs/
    |   |-- figures/                  # Portfolio-ready visualizations
    |   |-- final_report.md           # Final Markdown report
    |   +-- CSV tables                # Metrics and synthetic ranking
    |-- src/                          # Modular pipeline scripts
    |-- run_step1_generate_raw_data.py
    |-- run_step2_standardize_raw_data.py
    |-- run_step3_clean_standardized_data.py
    |-- run_step4_calculate_metrics.py
    +-- run_step5_generate_visuals_and_report.py

## Outputs

- data/processed/standardized_sensor_data.csv
- data/processed/cleaned_sensor_data.csv
- data/processed/cleaning_log.csv
- outputs/summary_metrics_by_trial.csv
- outputs/summary_metrics_by_material.csv
- outputs/material_ranking.csv
- outputs/final_report.md
- outputs/figures/

## Key Figures

![Workflow](outputs/figures/workflow_diagram.png)

![Material Ranking](outputs/figures/material_ranking_bar.png)

![Metric Heatmap](outputs/figures/metric_heatmap.png)

![Binned Pressure Response](outputs/figures/pressure_response_binned_median.png)

![Sensitivity vs Stability](outputs/figures/sensitivity_vs_stability.png)

## Skills Demonstrated

- Materials data pipeline design
- Raw instrument export handling
- Metadata-based unit conversion
- Data cleaning and traceability
- Sensor performance metric extraction
- Engineering ranking logic
- Python automation
- Reproducible research workflow
- AI-assisted coding workflow with human validation

## Limitations

This portfolio project uses synthetic demonstration data, simplified material behavior, and manually chosen ranking weights. It includes no real sensor fabrication, experimental validation, or proof that one material is scientifically superior. See the [final report](outputs/final_report.md) for the full presentation.
'''
    readme_path.write_text(readme, encoding="utf-8")


def validate_outputs(root: Path, figures_dir: Path, original_hashes: dict[str, str]) -> list[str]:
    errors = []; missing = [name for name in FIGURE_NAMES if not (figures_dir / name).exists() or (figures_dir / name).stat().st_size == 0]
    if missing: errors.append(f"Missing or empty figures: {missing}")
    if not (root / "outputs" / "final_report.md").exists(): errors.append("outputs/final_report.md was not created.")
    if not (root / "README.md").exists(): errors.append("README.md was not updated.")
    for relative_path, original_hash in original_hashes.items():
        if file_hash(root / relative_path) != original_hash: errors.append(f"Protected upstream output changed: {relative_path}")
    return errors


def main(project_root: Path | None = None) -> None:
    root = project_root or Path(__file__).resolve().parents[1]
    original_hashes = {relative: file_hash(root / relative) for relative in PROTECTED_INPUTS}
    data = load_inputs(root)
    outputs_dir, figures_dir = ensure_output_dirs(root)
    if HAS_MATPLOTLIB:
        apply_style()
        generated = [plot_workflow_diagram(figures_dir), plot_pressure_response_curves(data["cleaned"], figures_dir), plot_pressure_response_binned_median(data["cleaned"], figures_dir), plot_time_series_response(data["cleaned"], figures_dir), plot_hysteresis_comparison(data["cleaned"], figures_dir), plot_material_ranking(data["ranking"], figures_dir), plot_metric_heatmap_readable(data["ranking"], figures_dir), plot_sensitivity_vs_stability(data["material"], figures_dir), plot_trial_variability_categorical(data["trial"], figures_dir)]
    else:
        print("- Note: matplotlib unavailable in this runtime; using bundled Pillow PNG fallback.")
        generated = generate_figures_fallback(data, figures_dir)
    report_path = outputs_dir / "final_report.md"; generate_final_report(data, report_path); update_readme(root / "README.md"); problems = validate_outputs(root, figures_dir, original_hashes); ranking = data["ranking"].sort_values("rank")
    print("\nStep 5 presentation polish summary"); print(f"- Figures generated: {len(generated)}"); print("- Updated metric_heatmap.png"); print("- Updated trial_variability.png"); print("- Created pressure_response_binned_median.png"); print(f"- Updated final report: {report_path}"); print("- Updated README.md"); print(f"- Best ranked material under synthetic demo score: {ranking.iloc[0]['material_name']}")
    if problems:
        print("- Warning: expected output or preservation validation failed")
        for problem in problems: print(f"  - {problem}")
    else:
        print("- Expected figure failures: none"); print("- Confirmed core Step 1-4 output files were not modified")


if __name__ == "__main__":
    main()
