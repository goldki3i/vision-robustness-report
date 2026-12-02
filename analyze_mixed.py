"""2부 개선 전후 비교: Clean 학습(1부 cv_C) vs 손상 혼합 학습(step6 cv_C).

  python analyze_mixed.py                 # 본 실험
  python analyze_mixed.py --quick         # 동작 확인

판단 기준(사전 고정): mCA가 오르고(Seed 평균) Clean 정확도 하락이 1pp 이내.
짝지은 비교: Seed별 paired bootstrap 95% CI, McNemar exact(Seed별로 모델x조건 전체에 Holm 보정).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_robustness import (CONDITIONS, MODELS, SEVERITIES, correctness_matrix, mca_from_acc,
                                mean_sd, paired_compare, project_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--figdir", default="figures")
    args = parser.parse_args()
    tag = "quick" if args.quick else "train20000_test10000"
    base_dir = project_dir / "results" / ("robustness_quick" if args.quick else f"robustness_{tag}")
    mix_dir = project_dir / "results" / f"mixed_training_{tag}"
    out = project_dir / "results" / f"analysis_mixed_{tag}"
    fig_dir = project_dir / args.figdir
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(base_dir / "predictions.csv", encoding="utf-8-sig")
    mix = pd.read_csv(mix_dir / "predictions.csv", encoding="utf-8-sig")
    base["variant"], mix["variant"] = "clean_trained", "mixed_trained"
    models = [m for m in MODELS if m in set(mix.model)]
    seeds = sorted(mix.seed.unique().tolist())
    base = base[base.model.isin(models)]
    pred = pd.concat([base, mix], ignore_index=True)
    image_order = np.load(base_dir / "sample_indices.npz")["test"]
    assert np.array_equal(image_order, np.load(mix_dir / "sample_indices.npz")["test"])

    # 조건별 정확도 (Seed별)
    acc = (pred.groupby(["variant", "model", "seed", "condition", "level"])["correct"].mean() * 100).reset_index()
    acc = acc.rename(columns={"correct": "accuracy"})
    acc.to_csv(out / "accuracy_per_seed.csv", index=False, encoding="utf-8-sig")

    rows = []
    for (variant, model, seed), g in acc.groupby(["variant", "model", "seed"]):
        a = {(r.condition, int(r.level)): r.accuracy for r in g.itertuples()}
        rows.append({"variant": variant, "model": model, "seed": seed, "clean": a[("clean", 0)],
                     "mCA": mca_from_acc(a),
                     **{f"mean_{k}": float(np.mean([a[(k, v)] for v in vs])) for k, vs in SEVERITIES.items()}})
    mca = pd.DataFrame(rows)
    mca.to_csv(out / "mca_per_seed.csv", index=False, encoding="utf-8-sig")

    summ = []
    for model in models:
        b = mca[(mca.model == model) & (mca.variant == "clean_trained")].set_index("seed").loc[seeds]
        m = mca[(mca.model == model) & (mca.variant == "mixed_trained")].set_index("seed").loc[seeds]
        row = {"model": model}
        for col in ["clean", "mCA", "mean_noise", "mean_blur", "mean_dark"]:
            row[f"base_{col}_mean"], row[f"base_{col}_sd"] = mean_sd(b[col])
            row[f"mix_{col}_mean"], row[f"mix_{col}_sd"] = mean_sd(m[col])
            row[f"delta_{col}_mean"], row[f"delta_{col}_sd"] = mean_sd(m[col] - b[col])
        row["criterion_mCA_up"] = row["delta_mCA_mean"] > 0
        row["criterion_clean_drop_le_1pp"] = row["delta_clean_mean"] >= -1.0
        row["criterion_met"] = row["criterion_mCA_up"] and row["criterion_clean_drop_le_1pp"]
        summ.append(row)
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "before_after_summary.csv", index=False, encoding="utf-8-sig")

    cache = {}

    def getter(key, seed):
        model, variant = key.split("|")
        k = (model, variant, seed)
        if k not in cache:
            cache[k] = correctness_matrix(pred, model, seed, image_order, "variant", variant)
        return cache[k]

    groups = [(f"{m}|mixed_trained", f"{m}|clean_trained") for m in models]
    boot_df, mc_df = paired_compare(pred, groups, seeds, image_order, "a", "b", getter)
    boot_df.to_csv(out / "paired_bootstrap_mixed_vs_clean.csv", index=False, encoding="utf-8-sig")
    mc_df.to_csv(out / "mcnemar_mixed_vs_clean.csv", index=False, encoding="utf-8-sig")

    # 그림: 모델별 severity curve (개선 전 점선, 후 실선) + mCA/Clean 변화
    colors = {"ResNet50": "#4C72B0", "CLIP": "#DD8452", "DINOv2": "#55A868"}
    agg = acc.groupby(["variant", "model", "condition", "level"])["accuracy"].agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    for ax, (kind, levels) in zip(axes[:3], SEVERITIES.items()):
        for model in models:
            for variant, ls in (("clean_trained", "--"), ("mixed_trained", "-")):
                t = agg[(agg.variant == variant) & (agg.model == model)].set_index(["condition", "level"])
                pts = [t.loc[("clean", 0)]] + [t.loc[(kind, v)] for v in levels]
                ax.errorbar(range(len(pts)), [p["mean"] for p in pts], yerr=[p["std"] for p in pts],
                            ls=ls, marker="o", ms=4, capsize=2, color=colors[model],
                            label=f"{model} ({'mixed' if variant == 'mixed_trained' else 'clean'}-trained)")
        ax.set_xticks(range(len(levels) + 1), ["clean"] + [str(v) for v in levels])
        ax.set_title(kind)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(fontsize=7)
    ax = axes[3]
    x = np.arange(len(models))
    s = summary.set_index("model").loc[models]
    ax.bar(x - 0.2, s["delta_mCA_mean"], 0.4, yerr=s["delta_mCA_sd"], capsize=4, label="Δ mCA", color="#4C72B0")
    ax.bar(x + 0.2, s["delta_clean_mean"], 0.4, yerr=s["delta_clean_sd"], capsize=4, label="Δ Clean", color="#C44E52")
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(-1, color="gray", ls=":", lw=1)
    ax.set_xticks(x, models)
    ax.set_ylabel("mixed − clean-trained (pp)")
    ax.set_title("Change after mixed training (mean ± SD over seeds)")
    ax.legend()
    fig.suptitle("Clean-only vs corruption-mixed training (frozen encoder, same train/test images)")
    fig.savefig(fig_dir / "mixed_vs_baseline.png", dpi=150)
    plt.close(fig)

    print(summary[["model", "base_clean_mean", "mix_clean_mean", "delta_clean_mean",
                   "base_mCA_mean", "mix_mCA_mean", "delta_mCA_mean", "criterion_met"]].to_string())


if __name__ == "__main__":
    main()
