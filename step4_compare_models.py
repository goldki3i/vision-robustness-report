import csv

import matplotlib.pyplot as plt
import numpy as np

from step3_evaluate import MODEL_WEIGHTS, TRAIN_PER_CLASS, project_dir, run_evaluation


EXPANDED_TRAIN_PER_CLASS = 200


def main(train_per_class=EXPANDED_TRAIN_PER_CLASS):
    train_count = train_per_class * 10
    folder = (
        "model_comparison" if train_per_class == TRAIN_PER_CLASS
        else f"model_comparison_train_{train_count}"
    )
    result_dir = project_dir / "results" / folder
    comparison = []
    for model_name in MODEL_WEIGHTS:
        rows = run_evaluation(
            model_name,
            result_dir / model_name.lower(),
            show_plot=False,
            train_per_class=train_per_class,
        )
        comparison.extend({"model": model_name, **row} for row in rows)

    csv_path = result_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)

    conditions = list(dict.fromkeys(row["condition"] for row in comparison))
    positions = np.arange(len(conditions))
    width = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    metrics = [
        ("accuracy_percent", "Accuracy (%)"),
        ("drop_pp", "Drop from clean (percentage points)"),
    ]
    for ax, (metric, label) in zip(axes, metrics):
        for index, model_name in enumerate(MODEL_WEIGHTS):
            values = [row[metric] for row in comparison if row["model"] == model_name]
            bars = ax.bar(positions + (index - 1) * width, values, width, label=model_name)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set_xticks(positions, conditions)
        ax.set_ylabel(label)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.margins(y=0.18)
    axes[0].set_ylim(0, 112)
    axes[0].legend()
    fig.suptitle(f"CIFAR-10 model comparison: {train_count:,} training images")
    fig.savefig(result_dir / "comparison.png", dpi=150)
    print("세 모델 비교 결과:", csv_path, flush=True)
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
