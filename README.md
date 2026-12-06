# ANN paper: concrete-strength ANN

The MATLAB measured-data workflow and a separate Python chart-estimate demonstration are in [`ann_deliverables/`](./ann_deliverables/).

## Preview results without MATLAB

The manuscript does not include row-wise strength measurements, so I digitized approximate values from its strength charts into a separate demo dataset. To generate example metrics and figures without MATLAB:

```bash
cd /workspaces/ANN_paper/ann_deliverables
python -m pip install -r requirements-chart-demo.txt
python run_chart_digitized_demo.py
```

The generated files are in `ann_results_chart_estimates/`. These are **exploratory comparisons against approximate digitized chart values**, not verified experimental results; do not cite them as validated ANN performance.

## Train using your mix inputs (Python; aggregates optional)

If you prefer entering values in a window instead of editing an input CSV, start the GUI:

```bash
cd /workspaces/ANN_paper/ann_deliverables
python -m pip install -r requirements-chart-demo.txt
python concrete_ann_gui.py
```

The browser opens in prediction mode. Either enter mix inputs one at a time with **Add mix to prediction list**, or choose a CSV and click **Import CSV rows**. The download link provides a template with the active model's required input headers. Then click **Predict all listed mixes**. Compressive and flexural strengths are returned as outputs in a results table and comparison chart. You can remove rows, clear the list, or close the popup. The page also displays the reference model's Train/Validation/Test \(R\), \(R^2\), MSE, and RMSE table.

In Codespaces, open the **Ports** panel, open/forward port **8000**, and click its browser/open icon. The page shows regression, training-performance, 20-bin error-histogram, and LM training-state charts, plus batch prediction charts. The reference model accepts cement, silica fume, healing-agent dosage, and curing age. Its targets were digitized approximately from manuscript plots, so predictions and its displayed metrics/charts are illustrative—not validated experimental results. Each prediction batch saves `batch_mix_predictions.csv` and `batch_strength_predictions.png` under `ann_results_gui/`. The **Optional: train/refit using your measured dataset** section is only for entering measured strengths to train a replacement model. Stop the app with Ctrl+C in the terminal.

Alternatively, enter measured strengths in the [flexible template](/workspaces/ANN_paper/ann_deliverables/concrete_ann_data_flexible_template.csv) and train through the command line:

```bash
cd /path/to/ANN_paper/ann_deliverables
python -m pip install -r requirements-chart-demo.txt
python train_custom_concrete_ann.py --data concrete_ann_data_flexible_template.csv
```

To include fine and coarse aggregates when you have their values for all rows:

```bash
python train_custom_concrete_ann.py \
  --data concrete_ann_data_flexible_template.csv \
  --inputs Cement_pct,SilicaFume_pct,HealingAgent_pct,TestAge_days,FineAggregate_kg_m3,CoarseAggregate_kg_m3
```

This measured-data workflow outputs the same categories of metrics and figures, and can predict new mixes using the saved model. It cannot produce defensible metrics until you enter measured compressive and flexural strengths. It reports the \(R\) produced by your data; it cannot guarantee or tune results to a requested value such as 0.904.

## Run with measured data

For defensible research results, enter measured compressive and flexural strengths in [`concrete_ann_data_template.csv`](./ann_deliverables/concrete_ann_data_template.csv), then run [`train_concrete_ann.m`](./ann_deliverables/train_concrete_ann.m) in MATLAB R2020a or later with Deep Learning Toolbox. The model uses cement, silica fume, healing-agent dosage, and curing age; aggregates are not required. The MATLAB workflow writes metrics and 300-dpi figures to `ann_deliverables/ann_results/`.

See the [full instructions and limitations](./ann_deliverables/README.md) before interpreting either workflow.