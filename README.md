# SCREEN41 analysis code

This repository contains the analysis and figure-generation code for the manuscript on concurrent correlates of school-refusal symptoms in Chinese senior-high-school students.

The repository does not contain participant-level data. The companion data package is available from the authors on reasonable request. After obtaining the data package, copy its `data/` directory into this repository, or point scripts to the corresponding directories with their command-line arguments or environment variables.

## Quick start

From the repository root, create a Python environment and install the packages in `requirements.txt`.

```bash
python3 -m pip install -r requirements.txt
python3 code/analysis/run_csv_analysis.py --source data/binary_cutoff41 --output reruns/csv_analysis
python3 code/figures/figure3_predictor_networks.py --output figure_exports/figure3
```

The CSV analysis script starts from the supplied analysis CSV, checks the stored split and model outputs, and runs the documented SVM input-sensitivity analysis. It writes all new outputs to `reruns/` and does not modify the source data.

## Figure 3

The primary Figure 3 script is `code/figures/figure3_predictor_networks.py`. It reads saved network edge matrices and shared coordinates, then writes PDF, SVG and PNG files. The R script `code/figures/figure3_qgraph_alternative.R` is an alternative qgraph rendering. It can use `SCREEN41_DATA_DIR` and `SCREEN41_OUTPUT_DIR` when the data or output directories are outside the repository.

## Analysis scripts

- `code/analysis/reanalyse_binary.py` reproduces the stored binary machine-learning outputs from the CSV input.
- `code/analysis/reanalyse_binary_network.R` reproduces the group-network outputs.
- `code/analysis/run_extended_analysis.py` runs the school-held-out continuous-score analyses from the supplied school-group CSV.
- `code/analysis/network_revision.R` runs the full-sample network and entropy-weighting summaries.
- `code/analysis/run_csv_analysis.py` performs the reproducibility audit and the SVM input-sensitivity analysis from the supplied CSV.
- `code/analysis/expanded_python_analyses.py` and `expanded_network_analyses.R` are optional audits that require the original SAV file. Set `SCREEN41_SOURCE_SAV` before running them. The SAV file is not included in the companion data package.

## Data access

The data package contains the analysis CSV and supporting files needed by the scripts. Participant-level data are not included in this public code repository. Researchers may contact the corresponding author to request the data, subject to the applicable ethics and data-sharing requirements.

## Reproducibility

The scripts record seeds, software versions, input hashes and output manifests where applicable. The CSV values are used as supplied. The scripts do not reconstruct participant identities or infer classroom identifiers.
