#!/usr/bin/env python3
"""Run an exploratory LM ANN using strengths digitized from manuscript plots."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INPUT_COLUMNS = (
    "Cement_pct",
    "SilicaFume_pct",
    "HealingAgent_pct",
    "TestAge_days",
)
OUTPUT_COLUMNS = ("CompressiveStrength_MPa", "FlexuralStrength_MPa")
SPLITS = ("Train", "Validation", "Test")
OUTPUT_LABELS = ("Compressive strength (MPa)", "Flexural strength (MPa)")


def load_data(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        expected = {"MixID", *INPUT_COLUMNS, *OUTPUT_COLUMNS}
        missing = expected.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"{path} contains no data rows")
    mix_ids = np.array([row["MixID"] for row in rows], dtype=str)
    x = np.array(
        [[float(row[column]) for column in INPUT_COLUMNS] for row in rows],
        dtype=float,
    )
    y = np.array(
        [[float(row[column]) for column in OUTPUT_COLUMNS] for row in rows],
        dtype=float,
    )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Input and target values must all be finite numbers")
    return rows, mix_ids, x, y


def grouped_split(mix_ids, seed):
    groups = np.unique(mix_ids)
    if len(groups) < 3:
        raise ValueError("At least three unique MixID groups are required")
    shuffled = np.random.default_rng(seed).permutation(groups)
    proportions = np.array([0.70, 0.15, 0.15])
    allocations = np.floor(proportions * len(groups)).astype(int)
    remainder = len(groups) - int(allocations.sum())
    priority = sorted(
        range(len(proportions)),
        key=lambda index: (-(proportions[index] * len(groups) - allocations[index]), index),
    )
    for index in priority[:remainder]:
        allocations[index] += 1
    n_train, n_validation, _ = allocations
    train_groups = set(shuffled[:n_train])
    validation_groups = set(shuffled[n_train : n_train + n_validation])
    test_groups = set(shuffled[n_train + n_validation :])
    row_split = np.array(
        [
            "Train"
            if mix_id in train_groups
            else "Validation"
            if mix_id in validation_groups
            else "Test"
            for mix_id in mix_ids
        ]
    )
    return row_split


def normalize(values, minimum, maximum):
    span = maximum - minimum
    if np.any(span == 0):
        raise ValueError("Training data contain a constant input or target column")
    return (values - minimum) / span


def unpack_parameters(parameters, n_inputs, hidden, n_outputs):
    w1_size = n_inputs * hidden
    b1_size = hidden
    w2_size = hidden * n_outputs
    w1 = parameters[:w1_size].reshape(n_inputs, hidden)
    b1 = parameters[w1_size : w1_size + b1_size]
    w2_start = w1_size + b1_size
    w2 = parameters[w2_start : w2_start + w2_size].reshape(hidden, n_outputs)
    b2 = parameters[w2_start + w2_size :]
    return w1, b1, w2, b2


def predict(parameters, x, hidden, n_outputs):
    w1, b1, w2, b2 = unpack_parameters(parameters, x.shape[1], hidden, n_outputs)
    return np.tanh(x @ w1 + b1) @ w2 + b2


def residual_and_jacobian(parameters, x, y, hidden, n_outputs):
    n_samples, n_inputs = x.shape
    w1, b1, w2, b2 = unpack_parameters(parameters, n_inputs, hidden, n_outputs)
    hidden_values = np.tanh(x @ w1 + b1)
    residual = (hidden_values @ w2 + b2 - y).reshape(-1)
    w1_size = n_inputs * hidden
    b1_start = w1_size
    w2_start = b1_start + hidden
    b2_start = w2_start + hidden * n_outputs
    jacobian = np.zeros((n_samples * n_outputs, len(parameters)), dtype=float)

    for sample in range(n_samples):
        hidden_derivative = 1.0 - hidden_values[sample] ** 2
        for output in range(n_outputs):
            row = sample * n_outputs + output
            derivative = hidden_derivative * w2[:, output]
            jacobian[row, :w1_size] = np.outer(x[sample], derivative).reshape(-1)
            jacobian[row, b1_start:w2_start] = derivative
            w2_indices = w2_start + np.arange(hidden) * n_outputs + output
            jacobian[row, w2_indices] = hidden_values[sample]
            jacobian[row, b2_start + output] = 1.0
    return residual, jacobian


def train_lm(x_train, y_train, x_validation, y_validation, hidden, seed):
    n_inputs = x_train.shape[1]
    n_outputs = y_train.shape[1]
    rng = np.random.default_rng(seed)
    w1_limit = math.sqrt(6.0 / (n_inputs + hidden))
    w2_limit = math.sqrt(6.0 / (hidden + n_outputs))
    w1 = rng.uniform(-w1_limit, w1_limit, size=(n_inputs, hidden))
    b1 = np.zeros(hidden)
    w2 = rng.uniform(-w2_limit, w2_limit, size=(hidden, n_outputs))
    b2 = np.zeros(n_outputs)
    parameters = np.concatenate((w1.reshape(-1), b1, w2.reshape(-1), b2))
    damping = 1e-3
    best_parameters = parameters.copy()
    best_validation_mse = float(
        np.mean((predict(parameters, x_validation, hidden, n_outputs) - y_validation) ** 2)
    )
    no_validation_improvement = 0
    history = []
    max_epochs = 1000
    max_validation_failures = 6

    for epoch in range(max_epochs):
        residual, jacobian = residual_and_jacobian(
            parameters, x_train, y_train, hidden, n_outputs
        )
        gradient = jacobian.T @ residual
        gradient_norm = float(np.max(np.abs(gradient)))
        normal_matrix = jacobian.T @ jacobian
        diagonal = np.maximum(np.diag(normal_matrix), 1e-8)
        if gradient_norm < 1e-9:
            break
        try:
            step = np.linalg.solve(
                normal_matrix + damping * np.diag(diagonal), -gradient
            )
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(
                normal_matrix + damping * np.diag(diagonal), -gradient, rcond=None
            )[0]

        trial_parameters = parameters + step
        trial_residual = (
            predict(trial_parameters, x_train, hidden, n_outputs) - y_train
        ).reshape(-1)
        current_sse = float(residual @ residual)
        trial_sse = float(trial_residual @ trial_residual)
        if np.isfinite(trial_sse) and trial_sse < current_sse:
            parameters = trial_parameters
            damping = max(damping / 3.0, 1e-12)
            validation_mse = float(
                np.mean(
                    (
                        predict(parameters, x_validation, hidden, n_outputs)
                        - y_validation
                    )
                    ** 2
                )
            )
            if validation_mse < best_validation_mse:
                best_validation_mse = validation_mse
                best_parameters = parameters.copy()
                no_validation_improvement = 0
            else:
                no_validation_improvement += 1
        else:
            damping *= 10.0
            if damping > 1e12:
                break

        history.append(
            (
                epoch + 1,
                float(
                    np.mean(
                        (
                            predict(parameters, x_train, hidden, n_outputs)
                            - y_train
                        )
                        ** 2
                    )
                ),
                float(
                    np.mean(
                        (
                            predict(parameters, x_validation, hidden, n_outputs)
                            - y_validation
                        )
                        ** 2
                    )
                ),
                gradient_norm,
                damping,
                no_validation_improvement,
            )
        )
        if no_validation_improvement >= max_validation_failures:
            break
    if not history:
        history.append(
            (
                0,
                float(np.mean((predict(best_parameters, x_train, hidden, n_outputs) - y_train) ** 2)),
                best_validation_mse,
                0.0,
                damping,
                0,
            )
        )
    return best_parameters, history


def metrics(actual, predicted):
    error = actual - predicted
    r = float("nan")
    if len(actual) > 1 and np.std(actual) > 0 and np.std(predicted) > 0:
        r = float(np.corrcoef(actual, predicted)[0, 1])
    mse = float(np.mean(error**2))
    total_sum_squares = float(np.sum((actual - np.mean(actual)) ** 2))
    r_squared = float("nan") if total_sum_squares == 0 else 1.0 - float(np.sum(error**2)) / total_sum_squares
    return r, r_squared, mse, math.sqrt(mse)


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_table(path, metric_rows, selected_hidden):
    lines = [
        "# ANN metrics by hidden-layer size",
        "",
        "> Targets are approximate values digitized from manuscript plots. These are exploratory comparisons, not validated experimental results.",
        "",
        f"Selected architecture: **4-{selected_hidden}-2**, chosen by validation normalized RMSE.",
        "Values are rounded to four decimal places.",
    ]
    for output, heading in zip(OUTPUT_COLUMNS, OUTPUT_LABELS):
        lines.extend(
            [
                "",
                f"## {heading}",
                "",
                "| Hidden neurons | Split | Pearson R | R² | MSE (MPa²) | RMSE (MPa) |",
                "|---:|:---|---:|---:|---:|---:|",
            ]
        )
        for row in metric_rows:
            if row["Output"] != output:
                continue
            hidden = row["HiddenNeurons"]
            hidden_label = f"**{hidden} (selected)**" if hidden == selected_hidden else str(hidden)
            lines.append(
                f"| {hidden_label} | {row['Split']} | {float(row['PearsonR']):.4f} "
                f"| {float(row['R2']):.4f} | {float(row['MSE_MPa2']):.4f} "
                f"| {float(row['RMSE_MPa']):.4f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(output_dir, rows, row_split, y, predictions, selected_hidden, history, test_mse):
    colors = {"Train": "#2b6cb0", "Validation": "#dd6b20", "Test": "#c53030"}
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for output, label in enumerate(OUTPUT_LABELS):
        for split_index, split in enumerate((*SPLITS, "All")):
            axis = axes[output, split_index]
            mask = np.ones(len(row_split), dtype=bool) if split == "All" else row_split == split
            actual = y[mask, output]
            predicted_values = predictions[mask, output]
            r, r_squared, _, _ = metrics(actual, predicted_values)
            point_color = colors.get(split, "#4a5568")
            axis.scatter(actual, predicted_values, color=point_color, s=34, alpha=0.85)
            low = min(actual.min(), predicted_values.min())
            high = max(actual.max(), predicted_values.max())
            margin = max((high - low) * 0.08, 0.05)
            axis.plot([low - margin, high + margin], [low - margin, high + margin], "k--", lw=1)
            axis.set_title(f"{split}: R={r:.3f}, R2={r_squared:.3f}")
            axis.set_xlabel("Digitized chart value (MPa)")
            axis.set_ylabel("ANN estimate (MPa)")
            axis.grid(alpha=0.2)
        axes[output, 0].set_ylabel(f"{label}\nANN estimate (MPa)")
    fig.suptitle(f"Regression analysis - chart estimates, 4-{selected_hidden}-2")
    fig.savefig(output_dir / "chart_estimate_regression.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    sample_labels = [
        f"{row['MixID']}\n{row['TestAge_days']}d" for row in rows
    ]
    positions = np.arange(len(rows))
    for output, label in enumerate(OUTPUT_LABELS):
        axes[output].plot(positions, y[:, output], "ko-", label="Digitized chart value", ms=3)
        for split in SPLITS:
            mask = row_split == split
            axes[output].scatter(
                positions[mask],
                predictions[mask, output],
                color=colors[split],
                label=f"{split} prediction",
                s=26,
            )
        axes[output].set_ylabel(label)
        axes[output].grid(alpha=0.2)
        axes[output].legend(ncol=2, fontsize=8)
    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels(sample_labels, rotation=90, fontsize=7)
    fig.suptitle("Actual vs. predicted (targets are digitized chart estimates)")
    fig.savefig(output_dir / "chart_estimate_actual_vs_predicted.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    for output, label in enumerate(OUTPUT_LABELS):
        abs_error = np.abs(y[:, output] - predictions[:, output])
        axes[output].bar(positions, abs_error, color=[colors[split] for split in row_split])
        axes[output].set_ylabel(f"{label}\nAbsolute error (MPa)")
        axes[output].grid(axis="y", alpha=0.2)
    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels(sample_labels, rotation=90, fontsize=7)
    fig.suptitle("Absolute error against chart-digitized estimates")
    fig.savefig(output_dir / "chart_estimate_absolute_error.png", dpi=300)
    plt.close(fig)

    curve = np.asarray(history)
    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.plot(curve[:, 0], curve[:, 1], label="Training MSE")
    axis.plot(curve[:, 0], curve[:, 2], label="Validation MSE")
    best_epoch = int(np.argmin(curve[:, 2]))
    axis.scatter(
        [curve[best_epoch, 0]],
        [test_mse],
        color="#c53030",
        marker="D",
        label="Held-out test MSE (selected model)",
        zorder=4,
    )
    axis.axvline(
        curve[best_epoch, 0],
        color="black",
        linestyle=":",
        label="Best validation iteration",
    )
    axis.set_xlabel("LM iteration")
    axis.set_ylabel("Normalized MSE")
    axis.set_title(f"Training performance - {selected_hidden} hidden neurons")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.savefig(output_dir / "chart_estimate_training_performance.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    for output, label in enumerate(OUTPUT_LABELS):
        errors = y[:, output] - predictions[:, output]
        split_errors = [errors[row_split == split] for split in SPLITS]
        low, high = float(errors.min()), float(errors.max())
        if low == high:
            low, high = low - 0.5, high + 0.5
        bins = np.linspace(low, high, 21)
        axes[output].hist(
            split_errors,
            bins=bins,
            stacked=True,
            color=[colors[split] for split in SPLITS],
            label=SPLITS,
            edgecolor="white",
        )
        axes[output].axvline(0, color="#d69e2e", linewidth=2, label="Zero error")
        axes[output].set_title(label)
        axes[output].set_xlabel("Error = target - estimate (MPa)")
        axes[output].set_ylabel("Instances")
        axes[output].grid(axis="y", alpha=0.2)
        axes[output].legend()
    fig.suptitle("Error histogram with 20 bins - chart estimates")
    fig.savefig(output_dir / "chart_estimate_error_histogram.png", dpi=300)
    plt.close(fig)

    state = np.asarray(history)
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    axes[0].semilogy(state[:, 0], np.maximum(state[:, 3], 1e-14), color="#2b6cb0")
    axes[0].set_ylabel("Gradient norm")
    axes[0].set_title("LM training state (gradient, damping, validation checks)")
    axes[0].grid(alpha=0.2)
    axes[1].semilogy(state[:, 0], np.maximum(state[:, 4], 1e-14), color="#805ad5")
    axes[1].set_ylabel("LM damping (mu)")
    axes[1].grid(alpha=0.2)
    axes[2].plot(state[:, 0], state[:, 5], "d-", color="#9b2c2c")
    axes[2].set_ylabel("Validation checks")
    axes[2].set_xlabel("LM iteration")
    axes[2].grid(alpha=0.2)
    fig.savefig(output_dir / "chart_estimate_training_state.png", dpi=300)
    plt.close(fig)


def run(data_path, output_dir, seed):
    rows, mix_ids, x, y = load_data(data_path)
    row_split = grouped_split(mix_ids, seed)
    train_mask = row_split == "Train"
    validation_mask = row_split == "Validation"
    if not train_mask.any() or not validation_mask.any():
        raise ValueError("Grouped split did not produce both training and validation rows")

    x_min, x_max = x[train_mask].min(axis=0), x[train_mask].max(axis=0)
    y_min, y_max = y[train_mask].min(axis=0), y[train_mask].max(axis=0)
    x_scaled = normalize(x, x_min, x_max)
    y_scaled = normalize(y, y_min, y_max)
    output_dir.mkdir(parents=True, exist_ok=True)

    architectures = []
    fitted = {}
    for hidden in range(5, 16):
        parameters, history = train_lm(
            x_scaled[train_mask],
            y_scaled[train_mask],
            x_scaled[validation_mask],
            y_scaled[validation_mask],
            hidden,
            seed + hidden,
        )
        scaled_predictions = predict(parameters, x_scaled, hidden, len(OUTPUT_COLUMNS))
        predicted = scaled_predictions * (y_max - y_min) + y_min
        validation_rmse = math.sqrt(
            float(np.mean((scaled_predictions[validation_mask] - y_scaled[validation_mask]) ** 2))
        )
        architectures.append(
            {"HiddenNeurons": hidden, "ValidationNormalizedRMSE": validation_rmse}
        )
        fitted[hidden] = (parameters, history, predicted)

    selected_hidden = min(
        architectures,
        key=lambda item: (item["ValidationNormalizedRMSE"], item["HiddenNeurons"]),
    )["HiddenNeurons"]
    selected_parameters, history, predictions = fitted[selected_hidden]
    write_csv(
        output_dir / "chart_estimate_training_state.csv",
        ("Iteration", "TrainingMSE", "ValidationMSE", "GradientNorm", "LMDamping", "ValidationChecks"),
        [
            {
                "Iteration": int(row[0]),
                "TrainingMSE": f"{row[1]:.10g}",
                "ValidationMSE": f"{row[2]:.10g}",
                "GradientNorm": f"{row[3]:.10g}",
                "LMDamping": f"{row[4]:.10g}",
                "ValidationChecks": int(row[5]),
            }
            for row in history
        ],
    )
    np.savez_compressed(
        output_dir / "best_chart_estimate_ann.npz",
        parameters=selected_parameters,
        hidden=np.array(selected_hidden),
        input_columns=np.array(INPUT_COLUMNS),
        target_columns=np.array(OUTPUT_COLUMNS),
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )

    metric_rows = []
    for architecture in range(5, 16):
        predicted = fitted[architecture][2]
        for output, column in enumerate(OUTPUT_COLUMNS):
            for split in SPLITS:
                mask = row_split == split
                r, r_squared, mse, rmse = metrics(y[mask, output], predicted[mask, output])
                metric_rows.append(
                    {
                        "HiddenNeurons": architecture,
                        "Output": column,
                        "Split": split,
                        "PearsonR": f"{r:.8f}",
                        "R2": f"{r_squared:.8f}",
                        "MSE_MPa2": f"{mse:.8f}",
                        "RMSE_MPa": f"{rmse:.8f}",
                    }
                )
    write_metrics_table(
        output_dir / "chart_estimate_metrics_by_architecture.md",
        metric_rows,
        selected_hidden,
    )
    write_csv(
        output_dir / "chart_estimate_architecture_search.csv",
        ("HiddenNeurons", "ValidationNormalizedRMSE"),
        [
            {
                "HiddenNeurons": item["HiddenNeurons"],
                "ValidationNormalizedRMSE": f"{item['ValidationNormalizedRMSE']:.8f}",
            }
            for item in architectures
        ],
    )
    prediction_rows = []
    for index, row in enumerate(rows):
        prediction_rows.append(
            {
                "MixID": row["MixID"],
                "TestAge_days": row["TestAge_days"],
                "Split": row_split[index],
                "CompressiveStrength_chart_estimate_MPa": row[OUTPUT_COLUMNS[0]],
                "CompressiveStrength_ANN_MPa": f"{predictions[index, 0]:.6f}",
                "FlexuralStrength_chart_estimate_MPa": row[OUTPUT_COLUMNS[1]],
                "FlexuralStrength_ANN_MPa": f"{predictions[index, 1]:.6f}",
            }
        )
    write_csv(
        output_dir / "chart_estimate_predictions.csv",
        tuple(prediction_rows[0].keys()),
        prediction_rows,
    )
    write_csv(
        output_dir / "chart_estimate_selected_metrics.csv",
        ("Output", "Split", "PearsonR", "R2", "MSE_MPa2", "RMSE_MPa"),
        [
            {key: value for key, value in item.items() if key != "HiddenNeurons"}
            for item in metric_rows
            if int(item["HiddenNeurons"]) == selected_hidden
        ],
    )
    test_mask = row_split == "Test"
    test_mse = float(
        np.mean(
            (
                (predictions[test_mask] - y_min)
                / (y_max - y_min)
                - y_scaled[test_mask]
            )
            ** 2
        )
    )
    plot_results(
        output_dir, rows, row_split, y, predictions, selected_hidden, history, test_mse
    )

    print("WARNING: targets are approximate values digitized from manuscript plots.")
    print("These exploratory metrics are not a substitute for raw measured data.")
    print(f"Rows: {len(rows)}; unique mixes: {len(np.unique(mix_ids))}; split seed: {seed}")
    print("Split groups: " + ", ".join(
        f"{split}={len(set(mix_ids[row_split == split]))}" for split in SPLITS
    ))
    print(f"Selected architecture by validation normalized RMSE: 4-{selected_hidden}-2")
    print("Selected architecture metrics (chart-estimate comparison):")
    print("Output, Split, Pearson R, R2, MSE (MPa^2), RMSE (MPa)")
    for item in metric_rows:
        if int(item["HiddenNeurons"]) == selected_hidden:
            print(
                f"{item['Output']}, {item['Split']}, {item['PearsonR']}, "
                f"{item['R2']}, {item['MSE_MPa2']}, {item['RMSE_MPa']}"
            )
    print(f"Saved metrics table, CSV outputs, and figures to: {output_dir}")


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Exploratory ANN demo using plot-digitized, approximate targets."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=script_dir / "concrete_ann_data_chart_digitized_estimates.csv",
        help="CSV of chart-digitized target estimates",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "ann_results_chart_estimates",
        help="Directory for generated metrics and figures",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run(args.data, args.output, args.seed)


if __name__ == "__main__":
    main()
