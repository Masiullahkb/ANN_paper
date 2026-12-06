# 4. Artificial Neural Network Modelling

## 4.1 Dataset Development and Normalization

The experimental program contains 18 mix formulations, comprising six cement/silica-fume replacement levels (0, 10, 20, 30, 40, and 50%) and three crystalline healing-agent dosages (0.1, 0.2, and 0.3%). The manuscript describes strength measurements at 7 and 28 days; one record per mix and age therefore produces 36 rows. The selected four-input vector is

\[
\mathbf{x}_i =
[C_i,\; SF_i,\; H_i,\; t_i]^\mathsf{T},
\]

where \(C\) and \(SF\) denote cement and silica fume percentages, \(H\) is healing-agent dosage (%), and \(t\) is curing age (days). Fine- and coarse-aggregate contents are excluded because their per-mix values are not provided in the manuscript. The output vector is

\[
\mathbf{y}_i =
[f_{c,i},\; f_{f,i}]^\mathsf{T},
\]

where \(f_c\) and \(f_f\) are compressive and flexural strength (MPa), respectively. Curing age is explicitly included as an input so 7-day and 28-day measurements can be modeled together.

Table 1 of the supplied manuscript reports the three mix variables below. The manuscript describes strength trends and approximate endpoints, but it does not provide a complete row-wise set of measured compressive and flexural strengths. Therefore, the target matrix cannot be reconstructed from the document. The accompanying script exports exact min/max/mean values for all four inputs and both outputs to `data_summary.csv` once the measured rows are supplied.

| Variable available from the manuscript | Minimum | Maximum | Mean across the full dataset |
|---|---:|---:|---:|
| Cement (% of binder) | 50 | 100 | 75 |
| Silica fume (% replacement) | 0 | 50 | 25 |
| Healing agent (%) | 0.1 | 0.3 | 0.2 |
| Curing age (days) | 7 | 28 | 17.5\(^\ast\) |
| Compressive strength (MPa) | Row-wise data unavailable | Row-wise data unavailable | Not calculable |
| Flexural strength (MPa) | Row-wise data unavailable | Row-wise data unavailable | Not calculable |

The reported age mean assumes one observation at each age for all 18 mixes. After the measured data are entered, mix IDs—not individual rows—are randomly assigned to training, validation, and testing in an approximately 70:15:15 ratio. This keeps both age records for any given mix in the same partition and avoids leakage between ages of the same formulation. For 18 mixes, the split is 12/3/3 mix groups (24/6/6 rows for a complete two-age dataset). Min–max ranges are fitted on the training rows only and then applied unchanged to validation and test rows. Training values therefore map to \([0,1]\); a held-out value beyond the training range can map outside that interval. With only three held-out mix groups per partition, performance estimates remain exploratory and uncertain.

## 4.2 ANN Architecture and Training

A feedforward multilayer perceptron (MLP) is specified with four input neurons, one hidden layer, and two output neurons. Candidate topologies are \(4\text{–}h\text{–}2\), where \(h=5,\ldots,15\). A hyperbolic tangent sigmoid transfer function (`tansig`) is used in the hidden layer, and a linear transfer function (`purelin`) is used in the output layer to accommodate continuous strength predictions. The networks are trained using the Levenberg–Marquardt algorithm (`trainlm`).

This architecture range is substantially overparameterized for the available experimental design: the \(4\text{–}5\text{–}2\) and \(4\text{–}15\text{–}2\) networks have 37 and 107 trainable parameters, respectively, compared with only 12 independent mix groups in the training partition. The age measurements do not increase the number of independent formulations. Accordingly, the requested network sweep can be implemented, but its apparent fit and held-out metrics must be interpreted cautiously; additional independent mix designs or a more constrained model would be needed for strong generalization claims.

For each output and data partition, the coefficient of determination, mean squared error, and root mean squared error are calculated as

\[
R = \frac{\sum_{i=1}^{n}(y_i-\bar{y})(\hat{y}_i-\bar{\hat{y}})}
{\sqrt{\sum_{i=1}^{n}(y_i-\bar{y})^2 \sum_{i=1}^{n}(\hat{y}_i-\bar{\hat{y}})^2}},
\qquad
R^2 = 1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2},
\qquad
\mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2,
\qquad
\mathrm{RMSE} = \sqrt{\mathrm{MSE}},
\]

where \(y_i\), \(\hat{y}_i\), and \(\bar{y}\) are the measured, predicted, and mean measured strengths for the evaluated output and partition. \(R^2\) is computed directly from residual and total sums of squares; it is not the squared Pearson correlation coefficient by definition.

The hidden-layer size is selected using the lowest mean validation RMSE normalized by each output's training range, with mean validation \(R^2\) used only to break ties. This prevents the larger numerical scale of compressive strength from dominating selection in the two-output model. Reported MSE and RMSE remain in MPa-based units. The test subset remains untouched until final evaluation. This is preferable to selecting a network by its test RMSE, which would use the test set for model selection and bias the reported generalization estimate.

## 4.3 Model Performance and Validation

The supplied manuscript does not contain the measured output rows required to train or independently validate the specified four-input, two-output network. Consequently, a data-derived optimal hidden-layer size, train/validation/test metrics, absolute errors, and prediction plots cannot yet be reported. These values should be inserted only after the measured strengths have been entered in the accompanying CSV template and the MATLAB script has been run.

The abstract labels the ANN results as \(R^2\approx0.94\)–0.97, whereas the original compressive- and flexural-strength subsections report values denoted \(R\) (training/validation/testing/overall: 0.904/0.993/0.950/0.944 and 0.971/0.986/0.897/0.938, respectively) and validation MSE values of approximately 5.97 and 5.05. These are retained here only as manuscript-reported claims: the document does not supply the corresponding predictions, observations, split assignments, or enough data to reproduce them. The reported \(R\) values must not be relabeled as \(R^2\), and the reported MSE values cannot be independently verified or used to calculate RMSE from the supplied information. They should be checked against the original analysis files before being presented as validated results.

**Results to complete after supplying the measured dataset**

| Output | Selected hidden neurons | Split | Pearson \(R\) | \(R^2\) | MSE (MPa\(^2\)) | RMSE (MPa) |
|---|---:|---|---:|---:|---:|---:|
| Compressive strength | To be calculated | Training | — | — | — | — |
| Compressive strength | To be calculated | Validation | — | — | — | — |
| Compressive strength | To be calculated | Testing | — | — | — | — |
| Flexural strength | To be calculated | Training | — | — | — | — |
| Flexural strength | To be calculated | Validation | — | — | — | — |
| Flexural strength | To be calculated | Testing | — | — | — | — |
