# Running the concrete-strength ANN experiment

## What the experiment does

The MATLAB script trains a four-input, two-output feedforward ANN:

- **Inputs:** cement (%), silica fume (%), healing-agent dosage (%), and curing age (days).
- **Outputs:** measured compressive and flexural strength (MPa).
- **Model sweep:** one hidden layer with 5–15 neurons, `tansig` hidden activation, `purelin` output activation, and Levenberg–Marquardt training (`trainlm`).

Fine and coarse aggregate quantities have been removed because the manuscript does not provide per-mix aggregate values. The 18 formulations are represented at both 7 and 28 days, giving 36 rows when there is one observation per mix-age combination. Repeated `MixID` values are expected. The script keeps all records for a formulation in the same partition so that one age of a mix cannot appear in training while the other age appears in testing.

## Requirements

- MATLAB R2020a or later.
- Deep Learning Toolbox (formerly Neural Network Toolbox), which provides `fitnet`, `trainlm`, and `mapminmax`.
- The provided CSV template, completed with measured strengths.

No separate package installation is needed.

## Experiment steps

### Run the chart-digitized demonstration (no MATLAB required)

The manuscript has strength bar charts but no row-wise measurement table. To make the workflow runnable without inventing measured-data claims, this repository includes a separate CSV of values estimated from those plotted bars and a Python Levenberg–Marquardt demo. These are **approximate plot digitizations**, not the authors' raw data or verified laboratory measurements. Use this path only to inspect the workflow and example figures; do not report its metrics as validated experimental performance.

1. Install Python 3.9 or later and the small set of dependencies:

   ```bash
   python -m pip install -r requirements-chart-demo.txt
   ```

2. From the deliverables folder, run:

   ```bash
   python run_chart_digitized_demo.py
   ```

3. Find the all-architecture metrics in the readable [`chart_estimate_metrics_by_architecture.md`](./ann_results_chart_estimates/chart_estimate_metrics_by_architecture.md) table, along with predictions and 300-dpi figures in `ann_results_chart_estimates/`. The demo groups rows by `MixID` and uses a fixed seed; for the 18 formulations the split is 12/3/3 mix groups (24/6/6 rows).

The input file, [`concrete_ann_data_chart_digitized_estimates.csv`](./concrete_ann_data_chart_digitized_estimates.csv), is deliberately separate from the blank measured-data template. Its values were read approximately from rasterized bars and rounded to 0.1 MPa; the apparent precision does not make them measured observations. The script prints a warning and labels all outputs as chart estimates. Its architecture selection uses validation normalized RMSE; the test group is held out for final evaluation. The demo evaluates hidden sizes 5–15 with an explicit Python Levenberg–Marquardt implementation and min–max scaling fitted on training rows only.

### Run the measured-data MATLAB experiment

1. **Open the data template.** Edit [`concrete_ann_data_template.csv`](./concrete_ann_data_template.csv) in a spreadsheet application or text editor. Keep the header row unchanged and save it as CSV.
2. **Enter actual measured strengths for every row.** The template already contains the 18 mix IDs, cement/silica-fume proportions, healing-agent dosages, and 7-/28-day ages. Fill in the measured compressive and flexural strengths for each mix at each age. Use consistent units and a consistent definition of the reported strength (for example, replicate mean if that is how the experimental results are reported).
3. **Do not put chart estimates into the measured-data template.** The MATLAB script will stop with an explicit error while either strength column remains blank. For the chart-derived demonstration, use the separate Python workflow above.
4. **Run MATLAB.** Open MATLAB and run the script by its full path, or change to the deliverables folder and run it:

   ```matlab
   cd('/path/to/ANN_paper/ann_deliverables')
   run('train_concrete_ann.m')
   ```

   Replace `/path/to/ANN_paper` with the actual location of this repository. The script also works when launched from another current folder because input and output paths are resolved relative to the script.
5. **Review the console output.** MATLAB prints the input/output min–max–mean summary, selected architecture, and Pearson \(R\), \(R^2\), MSE, and RMSE for the selected network's train, validation, and test partitions.
6. **Inspect generated results.** The script creates `ann_deliverables/ann_results/` and writes:
   - `data_summary.csv` — min, max, and mean of all inputs and outputs.
   - `architecture_metrics.csv` — metrics for every hidden-layer size tested.
   - `selected_metrics.csv` — train/validation/test metrics for the selected architecture.
   - `sample_predictions.csv` — measured values, predictions, partition labels, and absolute errors for each input row.
   - `best_concrete_ann.mat` — trained network, normalization settings, and partition membership.
   - `regression_r2.png`, `measured_vs_predicted.png`, `absolute_error.png`, and `training_performance.png` — figures exported at 300 dpi.
7. **Use only the selected test results for final performance claims.** Architecture selection uses validation performance; the test partition is held out until the selected network is evaluated. Do not select the architecture based on test RMSE.

## Split, normalization, and metric interpretation

The script assigns unique `MixID` groups approximately 70/15/15 to train/validation/test. For 18 mix formulations this is 12/3/3 mix groups, or 24/6/6 rows when each formulation has one observation at both ages. Min–max scaling is fitted on training rows only and applied unchanged to validation and test rows. Held-out values can therefore fall outside \([0,1]\).

The reported `PearsonR` is the correlation coefficient \(R\); `R2` is calculated as \(1-\mathrm{SSE}/\mathrm{SST}\). They are not interchangeable. MSE is in MPa² and RMSE is in MPa. Architecture selection minimizes mean validation RMSE normalized by each output's training range, with mean validation \(R^2\) used as a tie-breaker so the larger compressive-strength scale does not dominate the two-output comparison.

## Important limitations

The supplied manuscript gives 18 mix formulations and strength bar charts, but no complete row-wise strength measurements. Removing aggregate inputs makes the input table complete, but does **not** supply verified target values. The separately generated chart estimates allow an illustrative run, but their results are only agreement with values read approximately from the same manuscript plots; they are not independent validation and must not be presented as experimental predictive accuracy.

Treat results as exploratory. The 18 unique formulations yield only 12 independent mix groups for training and 3 each for validation and testing. The \(4\text{–}h\text{–}2\) networks with \(h=5\)–15 have 37–107 trainable parameters, which is large relative to the number of independent formulations and creates substantial overfitting risk. The script uses a fixed random seed for repeatability, but a single grouped split is not a robust estimate of generalization.

## Publication files

- [`section4_ann_draft.md`](./section4_ann_draft.md) is a methods/results draft; numeric results remain explicitly pending until the measured dataset is complete.
- [`ann_figures.tex`](./ann_figures.tex) contains the flowchart and four-input network diagram. To make a PDF separately, run `pdflatex ann_figures.tex` from the deliverables folder with a LaTeX installation that includes TikZ.
- [`run_chart_digitized_demo.py`](./run_chart_digitized_demo.py) and [`concrete_ann_data_chart_digitized_estimates.csv`](./concrete_ann_data_chart_digitized_estimates.csv) produce exploratory, chart-derived demo outputs without MATLAB.
