#!/usr/bin/env python3
"""Train an LM ANN from measured concrete data with selectable input columns."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_chart_digitized_demo as ann


DEFAULT_INPUTS = (
    "Cement_pct",
    "SilicaFume_pct",
    "HealingAgent_pct",
    "TestAge_days",
)
DEFAULT_TARGETS = ("CompressiveStrength_MPa", "FlexuralStrength_MPa")
TARGET_LABELS = ("Compressive strength", "Flexural strength")
SPLITS = ("Train", "Validation", "Test")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no CSV header")
        return reader.fieldnames, list(reader)


def load_training_data(path, input_columns, target_columns):
    headers, rows = read_csv(path)
    required = {"MixID", *input_columns, *target_columns}
    missing = required.difference(headers)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if not rows:
        raise ValueError(f"{path} contains no data rows")
    if any(not row["MixID"].strip() for row in rows):
        raise ValueError("MixID must be filled for every row")

    try:
        x = np.array(
            [[float(row[column]) for column in input_columns] for row in rows],
            dtype=float,
        )
        y = np.array(
            [[float(row[column]) for column in target_columns] for row in rows],
            dtype=float,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Selected input and strength columns must contain numeric values on every row; "
            "fill all selected inputs and measured strength targets."
        ) from error
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Selected inputs and strength targets must all be finite numbers")
    return rows, np.array([row["MixID"] for row in rows], dtype=str), x, y


def load_prediction_data(path, input_columns):
    headers, rows = read_csv(path)
    missing = set(input_columns).difference(headers)
    if missing:
        raise ValueError(f"{path} is missing required input columns: {sorted(missing)}")
    if not rows:
        raise ValueError(f"{path} contains no prediction rows")
    try:
        x = np.array(
            [[float(row[column]) for column in input_columns] for row in rows],
            dtype=float,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Prediction input columns must contain numeric values on every row") from error
    if not np.isfinite(x).all():
        raise ValueError("Prediction inputs must all be finite numbers")
    return rows, x


def write_metrics_table(path, metric_rows, selected_hidden, target_columns, input_count):
    lines = [
        "# Measured-data ANN metrics by hidden-layer size",
        "",
        "Metrics are calculated against the user-provided measured strengths.",
        "",
        f"Selected architecture: **{input_count}-{selected_hidden}-2**. "
        "Selection uses validation normalized RMSE; test data are not used to select the model.",
        "Values are rounded to four decimal places.",
    ]
    for target, label in zip(target_columns, TARGET_LABELS):
        lines.extend(
            [
                "",
                f"## {label} ({target})",
                "",
                "| Hidden neurons | Split | Pearson R | R² | MSE (MPa²) | RMSE (MPa) |",
                "|---:|:---|---:|---:|---:|---:|",
            ]
        )
        for row in metric_rows:
            if row["Output"] != target:
                continue
            hidden = row["HiddenNeurons"]
            hidden_label = f"**{hidden} (selected)**" if hidden == selected_hidden else str(hidden)
            lines.append(
                f"| {hidden_label} | {row['Split']} | {float(row['PearsonR']):.4f} "
                f"| {float(row['R2']):.4f} | {float(row['MSE_MPa2']):.4f} "
                f"| {float(row['RMSE_MPa']):.4f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(
    output_dir,
    rows,
    row_split,
    y,
    predictions,
    target_columns,
    hidden,
    history,
    input_count,
    test_mse,
):
    colors = {"Train": "#2b6cb0", "Validation": "#dd6b20", "Test": "#c53030"}
    labels = [row.get("MixID", str(index + 1)) for index, row in enumerate(rows)]
    positions = np.arange(len(rows))

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), constrained_layout=True)
    for output, target in enumerate(target_columns):
        for split_index, split in enumerate((*SPLITS, "All")):
            axis = axes[output, split_index]
            mask = np.ones(len(row_split), dtype=bool) if split == "All" else row_split == split
            actual, estimate = y[mask, output], predictions[mask, output]
            r, r_squared, _, _ = ann.metrics(actual, estimate)
            axis.scatter(actual, estimate, color=colors.get(split, "#4a5568"), s=34, alpha=0.85)
            low = min(actual.min(), estimate.min())
            high = max(actual.max(), estimate.max())
            margin = max((high - low) * 0.08, 0.05)
            axis.plot([low - margin, high + margin], [low - margin, high + margin], "k--", lw=1)
            axis.set_title(f"{split}: R={r:.3f}, R²={r_squared:.3f}")
            axis.set_xlabel("Measured strength (MPa)")
            axis.set_ylabel("ANN prediction (MPa)")
            axis.grid(alpha=0.2)
        axes[output, 0].set_ylabel(f"{TARGET_LABELS[output]}\nANN prediction (MPa)")
    fig.suptitle(f"Measured-data regression plots - {input_count}-{hidden}-2")
    fig.savefig(output_dir / "regression_r2.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    for output, target in enumerate(target_columns):
        axes[output].plot(positions, y[:, output], "ko-", label="Measured", ms=3)
        for split in SPLITS:
            mask = row_split == split
            axes[output].scatter(
                positions[mask],
                predictions[mask, output],
                color=colors[split],
                label=f"{split} prediction",
                s=26,
            )
        axes[output].set_ylabel(f"{TARGET_LABELS[output]} (MPa)")
        axes[output].grid(alpha=0.2)
        axes[output].legend(ncol=2, fontsize=8)
    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels(labels, rotation=90, fontsize=7)
    fig.suptitle("Measured vs. predicted strength")
    fig.savefig(output_dir / "measured_vs_predicted.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    for output, target in enumerate(target_columns):
        error = np.abs(y[:, output] - predictions[:, output])
        axes[output].bar(positions, error, color=[colors[split] for split in row_split])
        axes[output].set_ylabel(f"{TARGET_LABELS[output]}\nAbsolute error (MPa)")
        axes[output].grid(axis="y", alpha=0.2)
    axes[-1].set_xticks(positions)
    axes[-1].set_xticklabels(labels, rotation=90, fontsize=7)
    fig.suptitle("Absolute error against measured strengths")
    fig.savefig(output_dir / "absolute_error.png", dpi=300)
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
    axis.axvline(curve[best_epoch, 0], color="black", linestyle=":", label="Best validation iteration")
    axis.set_xlabel("LM iteration")
    axis.set_ylabel("Normalized MSE")
    axis.set_title(f"Training performance - {hidden} hidden neurons")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.savefig(output_dir / "training_performance.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    for output, label in enumerate(TARGET_LABELS):
        errors = y[:, output] - predictions[:, output]
        split_errors = [errors[row_split == split] for split in SPLITS]
        low, high = float(errors.min()), float(errors.max())
        if low == high:
            low, high = low - 0.5, high + 0.5
        axes[output].hist(
            split_errors,
            bins=np.linspace(low, high, 21),
            stacked=True,
            color=[colors[split] for split in SPLITS],
            label=SPLITS,
            edgecolor="white",
        )
        axes[output].axvline(0, color="#d69e2e", linewidth=2, label="Zero error")
        axes[output].set_title(label)
        axes[output].set_xlabel("Error = measured - predicted (MPa)")
        axes[output].set_ylabel("Instances")
        axes[output].grid(axis="y", alpha=0.2)
        axes[output].legend()
    fig.suptitle("Error histogram with 20 bins")
    fig.savefig(output_dir / "error_histogram.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, constrained_layout=True)
    axes[0].semilogy(curve[:, 0], np.maximum(curve[:, 3], 1e-14), color="#2b6cb0")
    axes[0].set_ylabel("Gradient norm")
    axes[0].set_title("LM training state (gradient, damping, validation checks)")
    axes[0].grid(alpha=0.2)
    axes[1].semilogy(curve[:, 0], np.maximum(curve[:, 4], 1e-14), color="#805ad5")
    axes[1].set_ylabel("LM damping (mu)")
    axes[1].grid(alpha=0.2)
    axes[2].plot(curve[:, 0], curve[:, 5], "d-", color="#9b2c2c")
    axes[2].set_ylabel("Validation checks")
    axes[2].set_xlabel("LM iteration")
    axes[2].grid(alpha=0.2)
    fig.savefig(output_dir / "training_state.png", dpi=300)
    plt.close(fig)


def save_model(path, parameters, hidden, input_columns, target_columns, x_min, x_max, y_min, y_max):
    np.savez_compressed(
        path,
        parameters=parameters,
        hidden=np.array(hidden),
        input_columns=np.array(input_columns),
        target_columns=np.array(target_columns),
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
    )


def load_model(path):
    with np.load(path, allow_pickle=False) as archive:
        return {
            "parameters": archive["parameters"],
            "hidden": int(archive["hidden"]),
            "input_columns": tuple(str(value) for value in archive["input_columns"]),
            "target_columns": tuple(str(value) for value in archive["target_columns"]),
            "x_min": archive["x_min"],
            "x_max": archive["x_max"],
            "y_min": archive["y_min"],
            "y_max": archive["y_max"],
        }


def run_training(data_path, output_dir, input_columns, target_columns, seed, predict_csv):
    rows, mix_ids, x, y = load_training_data(data_path, input_columns, target_columns)
    return run_training_data(
        rows, mix_ids, x, y, output_dir, input_columns, target_columns, seed, predict_csv
    )


def run_training_data(rows, mix_ids, x, y, output_dir, input_columns, target_columns, seed, predict_csv=None):
    row_split = ann.grouped_split(mix_ids, seed)
    train_mask, validation_mask = row_split == "Train", row_split == "Validation"
    x_min, x_max = x[train_mask].min(axis=0), x[train_mask].max(axis=0)
    y_min, y_max = y[train_mask].min(axis=0), y[train_mask].max(axis=0)
    x_scaled = ann.normalize(x, x_min, x_max)
    y_scaled = ann.normalize(y, y_min, y_max)
    output_dir.mkdir(parents=True, exist_ok=True)

    architecture_metrics = []
    fitted = {}
    for hidden in range(5, 16):
        parameters, history = ann.train_lm(
            x_scaled[train_mask],
            y_scaled[train_mask],
            x_scaled[validation_mask],
            y_scaled[validation_mask],
            hidden,
            seed + hidden,
        )
        prediction_scaled = ann.predict(parameters, x_scaled, hidden, len(target_columns))
        prediction = prediction_scaled * (y_max - y_min) + y_min
        validation_rmse = math.sqrt(
            float(np.mean((prediction_scaled[validation_mask] - y_scaled[validation_mask]) ** 2))
        )
        architecture_metrics.append(
            {"HiddenNeurons": hidden, "ValidationNormalizedRMSE": validation_rmse}
        )
        fitted[hidden] = (parameters, history, prediction)

    selected_hidden = min(
        architecture_metrics,
        key=lambda item: (item["ValidationNormalizedRMSE"], item["HiddenNeurons"]),
    )["HiddenNeurons"]
    parameters, history, predictions = fitted[selected_hidden]
    ann.write_csv(
        output_dir / "training_state.csv",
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
    metric_rows = []
    for hidden in range(5, 16):
        prediction = fitted[hidden][2]
        for output, target in enumerate(target_columns):
            for split in SPLITS:
                mask = row_split == split
                r, r_squared, mse, rmse = ann.metrics(y[mask, output], prediction[mask, output])
                metric_rows.append(
                    {
                        "HiddenNeurons": hidden,
                        "Output": target,
                        "Split": split,
                        "PearsonR": f"{r:.8f}",
                        "R2": f"{r_squared:.8f}",
                        "MSE_MPa2": f"{mse:.8f}",
                        "RMSE_MPa": f"{rmse:.8f}",
                    }
                )
    write_metrics_table(
        output_dir / "metrics_by_architecture.md",
        metric_rows,
        selected_hidden,
        target_columns,
        len(input_columns),
    )
    ann.write_csv(
        output_dir / "architecture_search.csv",
        ("HiddenNeurons", "ValidationNormalizedRMSE"),
        [
            {
                "HiddenNeurons": item["HiddenNeurons"],
                "ValidationNormalizedRMSE": f"{item['ValidationNormalizedRMSE']:.8f}",
            }
            for item in architecture_metrics
        ],
    )
    selected_rows = [
        {key: value for key, value in item.items() if key != "HiddenNeurons"}
        for item in metric_rows
        if item["HiddenNeurons"] == selected_hidden
    ]
    ann.write_csv(
        output_dir / "selected_metrics.csv",
        ("Output", "Split", "PearsonR", "R2", "MSE_MPa2", "RMSE_MPa"),
        selected_rows,
    )

    prediction_rows = []
    for index, row in enumerate(rows):
        result = {
            "MixID": row["MixID"],
            "Split": row_split[index],
        }
        for output, target in enumerate(target_columns):
            result[f"{target}_Measured"] = row[target]
            result[f"{target}_Predicted"] = f"{predictions[index, output]:.6f}"
            result[f"{target}_AbsoluteError"] = f"{abs(y[index, output] - predictions[index, output]):.6f}"
        prediction_rows.append(result)
    ann.write_csv(
        output_dir / "sample_predictions.csv",
        tuple(prediction_rows[0].keys()),
        prediction_rows,
    )
    save_model(
        output_dir / "trained_concrete_ann.npz",
        parameters,
        selected_hidden,
        input_columns,
        target_columns,
        x_min,
        x_max,
        y_min,
        y_max,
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
        output_dir,
        rows,
        row_split,
        y,
        predictions,
        target_columns,
        selected_hidden,
        history,
        len(input_columns),
        test_mse,
    )

    print(f"Inputs: {', '.join(input_columns)}")
    print(f"Mix groups: {len(np.unique(mix_ids))}; split seed: {seed}")
    print(", ".join(f"{split}={len(set(mix_ids[row_split == split]))}" for split in SPLITS))
    print(f"Selected architecture by validation normalized RMSE: {len(input_columns)}-{selected_hidden}-2")
    print("Selected-model metrics against supplied measured targets:")
    print("Output, Split, Pearson R, R2, MSE (MPa^2), RMSE (MPa)")
    for item in selected_rows:
        print(
            f"{item['Output']}, {item['Split']}, {item['PearsonR']}, "
            f"{item['R2']}, {item['MSE_MPa2']}, {item['RMSE_MPa']}"
        )
    if predict_csv:
        write_new_predictions(predict_csv, output_dir / "trained_concrete_ann.npz", output_dir / "new_mix_predictions.csv")
    print(f"Saved metrics, model, predictions, and figures to: {output_dir}")
    return {
        "selected_hidden": selected_hidden,
        "selected_metrics": selected_rows,
        "model_path": output_dir / "trained_concrete_ann.npz",
        "output_dir": output_dir,
    }


def write_new_predictions(data_path, model_path, output_path):
    model = load_model(model_path)
    rows, x = load_prediction_data(data_path, model["input_columns"])
    x_scaled = ann.normalize(x, model["x_min"], model["x_max"])
    prediction_scaled = ann.predict(
        model["parameters"], x_scaled, model["hidden"], len(model["target_columns"])
    )
    predictions = prediction_scaled * (model["y_max"] - model["y_min"]) + model["y_min"]
    result_rows = []
    for index, row in enumerate(rows):
        result = {"MixID": row.get("MixID", f"sample_{index + 1}")}
        for column in model["input_columns"]:
            result[column] = row[column]
        for output, target in enumerate(model["target_columns"]):
            result[f"{target}_Predicted_MPa"] = f"{predictions[index, output]:.6f}"
        result_rows.append(result)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ann.write_csv(output_path, tuple(result_rows[0].keys()), result_rows)
    print(f"Predictions for new mixes saved to: {output_path}")


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train an ANN from measured strengths with optional aggregate inputs."
    )
    parser.add_argument("--data", type=Path, help="CSV containing measured targets and selected inputs")
    parser.add_argument(
        "--inputs",
        default=",".join(DEFAULT_INPUTS),
        help="Comma-separated input columns; add FineAggregate_kg_m3 and/or CoarseAggregate_kg_m3 if available",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "ann_results_custom",
        help="Output directory for metrics, model, predictions, and figures",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--predict-csv", type=Path, help="Optional new-mix CSV to predict after training")
    parser.add_argument("--model", type=Path, help="Saved NPZ model for prediction-only mode")
    parser.add_argument("--predict-only", type=Path, help="Predict new mixes from this CSV using --model")
    args = parser.parse_args()

    if args.predict_only:
        if not args.model:
            parser.error("--predict-only requires --model")
        write_new_predictions(
            args.predict_only, args.model, args.output / "new_mix_predictions.csv"
        )
        return
    if args.model:
        parser.error("--model is only used together with --predict-only")
    if not args.data:
        parser.error("--data is required unless --predict-only is used")
    input_columns = tuple(column.strip() for column in args.inputs.split(",") if column.strip())
    if not input_columns:
        parser.error("--inputs must name at least one column")
    target_columns = DEFAULT_TARGETS
    if set(input_columns).intersection({"MixID", *target_columns}):
        parser.error("Input columns must not include MixID or either strength target")
    run_training(
        args.data,
        args.output,
        input_columns,
        target_columns,
        args.seed,
        args.predict_csv,
    )


if __name__ == "__main__":
    main()
