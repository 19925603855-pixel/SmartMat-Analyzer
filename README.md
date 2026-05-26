# SmartMat-Analyzer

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
