# ANN paper: concrete-strength ANN

The MATLAB measured-data workflow and a separate Python chart-estimate demonstration are in [`ann_deliverables/`](./ann_deliverables/).

## Preview results without MATLAB

The manuscript does not include row-wise strength measurements, so I digitized approximate values from its strength charts into a separate demo dataset. To generate example metrics and figures without MATLAB:

```bash
cd /path/to/ANN_paper/ann_deliverables
python -m pip install -r requirements-chart-demo.txt
python run_chart_digitized_demo.py
```

The generated files are in `ann_results_chart_estimates/`. These are **exploratory comparisons against approximate digitized chart values**, not verified experimental results; do not cite them as validated ANN performance.

## Run with measured data

For defensible research results, enter measured compressive and flexural strengths in [`concrete_ann_data_template.csv`](./ann_deliverables/concrete_ann_data_template.csv), then run [`train_concrete_ann.m`](./ann_deliverables/train_concrete_ann.m) in MATLAB R2020a or later with Deep Learning Toolbox. The model uses cement, silica fume, healing-agent dosage, and curing age; aggregates are not required. The MATLAB workflow writes metrics and 300-dpi figures to `ann_deliverables/ann_results/`.

See the [full instructions and limitations](./ann_deliverables/README.md) before interpreting either workflow.