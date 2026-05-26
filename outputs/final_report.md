# SmartMat-Analyzer Final Report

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

Step 3 reduced **90,434** standardized rows to **90,387** cleaned rows by removing **47** exact duplicates. It handled **210** missing measurement entries through within-trial interpolation, temperature filling, or pressure recalculation and flagged/corrected **31** extreme signal spikes. Raw backup channels remain available for traceability, while baseline-corrected and lightly smoothed signal channels support metric extraction.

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

| Rank | Material | Final score | Main strength | Main weakness |
|---:|---|---:|---|---|
| 1 | Porous-Elastomer | 0.705 | high low-pressure sensitivity | weaker signal-to-noise ratio |
| 2 | PDMS-CNT | 0.622 | high overall sensitivity | higher cycle variation |
| 3 | Ecoflex-Graphene | 0.550 | strong response linearity | lower low-pressure sensitivity |
| 4 | MXene-PDMS | 0.462 | strong response linearity | slower response |
| 5 | Hydrogel-Ionic | 0.139 | high low-pressure sensitivity | lower overall sensitivity |

**Caution:** This ranking is based on synthetic demo scoring and a manually defined weighting system. These results are not experimental conclusions.

## 9. Interpretation

Under this synthetic scoring system, **Porous-Elastomer** ranks first (score **0.705**) with high low-pressure sensitivity. **PDMS-CNT** ranks second, showing high overall sensitivity but also higher cycle variation. **Ecoflex-Graphene** is supported by strong response linearity. The lowest-scoring material, **Hydrogel-Ionic**, is constrained by lower overall sensitivity under the chosen metrics and weights.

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
