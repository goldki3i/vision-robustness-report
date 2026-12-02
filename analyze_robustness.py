"""1부 결과 분석: mCA, Drop/Retention, 클래스별 recall, 모델 간 짝지은 비교.

입력: results/<run>/summary.csv, per_seed.csv, predictions.csv (step5_robustness_night.py 산출물)
출력: results/analysis_<run>/ 의 CSV와 figures/ 의 그림

  python analyze_robustness.py                       # 기본 전체 실행 결과
  python analyze_robustness.py --run robustness_quick  # 동작 확인용

통계:
- mCA = 손상 유형별로 강도 평균을 낸 뒤 3개 유형을 같은 비중으로 평균
- Seed별로 같은 테스트 이미지에 대한 짝지은 비교
  * paired bootstrap(이미지 재표집, B=2000) 95% CI: 정확도 차이 및 mCA 차이
  * McNemar exact test(불일치 쌍에 대한 이항검정), Seed별로 (모델쌍 x 조건) 전체에 Holm 보정
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

project_dir = Path(__file__).resolve().parent
SEVERITIES = {"noise": [5, 10, 15, 25], "blur": [3, 5, 7], "dark": [20, 40, 60, 80]}
CONDITIONS = [("clean", 0)] + [(k, v) for k, vs in SEVERITIES.items() for v in vs]
MODELS = ["ResNet50", "CLIP", "DINOv2"]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
B = 2000
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                     "legend.fontsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12})
DPI = 200
BOOT_SEED = 2026


def mca_from_acc(acc):
    """acc: dict[(kind, level)] -> 정확도. 유형 내 강도 평균 후 유형 평균."""
    return float(np.mean([np.mean([acc[(k, v)] for v in vs]) for k, vs in SEVERITIES.items()]))


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def mcnemar_exact(a_correct, b_correct):
    b01 = int(np.sum(a_correct & ~b_correct))  # A만 맞음
    b10 = int(np.sum(~a_correct & b_correct))  # B만 맞음
    n = b01 + b10
    p = 1.0 if n == 0 else binomtest(b01, n, 0.5).pvalue
    return b01, b10, p


def correctness_matrix(pred, model, seed, image_order, variant_col=None, variant=None):
    """(조건 수, 이미지 수) bool 행렬. 이미지 순서를 image_order에 맞춘다."""
    sub = pred[(pred.model == model) & (pred.seed == seed)]
    if variant_col is not None:
        sub = sub[sub[variant_col] == variant]
    rows = []
    for kind, level in CONDITIONS:
        s = sub[(sub.condition == kind) & (sub.level == level)].set_index("image_index")
        rows.append(s.loc[image_order, "correct"].to_numpy().astype(bool))
    return np.vstack(rows)


def bootstrap_diff(ca, cb, n_boot=B, seed=BOOT_SEED):
    """ca, cb: (조건, 이미지) 정확 여부. 조건별 정확도 차이와 mCA 차이의 95% CI (A-B, %p)."""
    rng = np.random.default_rng(seed)
    n = ca.shape[1]
    diff = (ca.astype(np.float32) - cb.astype(np.float32))
    boot = np.empty((n_boot, ca.shape[0]), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = diff[:, idx].mean(axis=1) * 100
    cond_idx = {c: i for i, c in enumerate(CONDITIONS)}
    boot_mca = np.mean([boot[:, [cond_idx[(k, v)] for v in vs]].mean(axis=1)
                        for k, vs in SEVERITIES.items()], axis=0)
    point = diff.mean(axis=1) * 100
    point_mca = mca_from_acc({c: point[i] for i, c in enumerate(CONDITIONS)})
    cond_ci = np.percentile(boot, [2.5, 97.5], axis=0)
    mca_ci = np.percentile(boot_mca, [2.5, 97.5])
    return point, cond_ci, point_mca, mca_ci


def paired_compare(pred, groups, seeds, image_order, label_a, label_b, getter):
    """getter(group, seed) -> correctness matrix. groups: [(a, b), ...]."""
    boot_rows, mc_rows = [], []
    for seed in seeds:
        seed_rows = []
        for a, b in groups:
            ca, cb = getter(a, seed), getter(b, seed)
            point, cond_ci, pm, mci = bootstrap_diff(ca, cb)
            boot_rows.append({label_a: a, label_b: b, "seed": seed, "condition": "mCA", "level": "",
                              "diff_pp": pm, "ci95_low": mci[0], "ci95_high": mci[1]})
            for i, (kind, level) in enumerate(CONDITIONS):
                boot_rows.append({label_a: a, label_b: b, "seed": seed, "condition": kind, "level": level,
                                  "diff_pp": point[i], "ci95_low": cond_ci[0, i], "ci95_high": cond_ci[1, i]})
                b01, b10, p = mcnemar_exact(ca[i], cb[i])
                seed_rows.append({label_a: a, label_b: b, "seed": seed, "condition": kind, "level": level,
                                  "acc_a": ca[i].mean() * 100, "acc_b": cb[i].mean() * 100,
                                  "only_a_correct": b01, "only_b_correct": b10, "p_exact": p})
        adj = holm([r["p_exact"] for r in seed_rows])
        for r, q in zip(seed_rows, adj):
            r["p_holm"] = q
            r["significant_holm_0.05"] = bool(q < 0.05)
        mc_rows.extend(seed_rows)
    return pd.DataFrame(boot_rows), pd.DataFrame(mc_rows)


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")
    return float(np.mean(values)), sd


def extra_outputs(pred, acc_table, recall_agg, models, seeds, out, fig_dir):
    """표4(가장 많이 떨어진 클래스, 혼동 쌍)와 히트맵·손상 예시 그림."""
    type_cols = ["clean"] + list(SEVERITIES)
    # 클래스별 recall: 유형 평균(Seed별 계산 후 평균)
    r = (pred.groupby(["model", "seed", "condition", "level", "true"])["correct"].mean() * 100).reset_index()
    r_type = r.groupby(["model", "seed", "condition", "true"])["correct"].mean().reset_index()
    r_type = r_type.groupby(["model", "condition", "true"])["correct"].agg(["mean", "std"]).reset_index()
    r_type.columns = ["model", "type", "class", "recall_mean", "recall_sd"]
    r_type.to_csv(out / "class_recall_by_type.csv", index=False, encoding="utf-8-sig")
    drops = []
    for m in models:
        t = r_type[r_type.model == m].set_index(["type", "class"])["recall_mean"]
        for k in SEVERITIES:
            d = {c: t.loc[("clean", c)] - t.loc[(k, c)] for c in CLASSES}
            order = sorted(d, key=d.get, reverse=True)
            drops.append({"model": m, "type": k,
                          "most_dropped_class": order[0], "drop_pp": d[order[0]],
                          "clean_recall": t.loc[("clean", order[0])], "type_avg_recall": t.loc[(k, order[0])],
                          "second": order[1], "second_drop_pp": d[order[1]],
                          "least_dropped_class": order[-1], "least_drop_pp": d[order[-1]]})
    pd.DataFrame(drops).to_csv(out / "most_dropped_class.csv", index=False, encoding="utf-8-sig")

    # 가장 많은 혼동 쌍 (Seed 합산, 조건: clean과 각 유형 전체 강도)
    conf_rows = []
    wrong = pred[pred.correct == 0]
    for m in models:
        for k in type_cols:
            w = wrong[(wrong.model == m) & (wrong.condition == k)]
            total = len(pred[(pred.model == m) & (pred.condition == k)])
            top = w.groupby(["true", "predicted"]).size().sort_values(ascending=False).head(5)
            for rank, ((t, p), n) in enumerate(top.items(), 1):
                conf_rows.append({"model": m, "condition_type": k, "rank": rank, "true": t, "predicted": p,
                                  "count_pooled": int(n), "share_of_all_predictions_percent": 100 * n / total,
                                  "share_of_errors_percent": 100 * n / len(w)})
    pd.DataFrame(conf_rows).to_csv(out / "top_confusion_pairs.csv", index=False, encoding="utf-8-sig")

    # 그림: 조건별 Drop 히트맵 (cv_C)
    cv = acc_table[acc_table.classifier == "cv_C"]
    conds = CONDITIONS[1:]
    mat = np.array([[cv[(cv.model == m) & (cv.condition == k) & (cv.level == v)].drop_pp_mean.iloc[0]
                     for k, v in conds] for m in models])
    accm = np.array([[cv[(cv.model == m) & (cv.condition == k) & (cv.level == v)].acc_mean.iloc[0]
                      for k, v in conds] for m in models])
    fig, ax = plt.subplots(figsize=(15, 1.6 + 1.1 * len(models)), layout="constrained")
    im = ax.imshow(mat, cmap="Reds", vmin=0, vmax=max(1, np.nanmax(mat)), aspect="auto")
    for i in range(len(models)):
        for j in range(len(conds)):
            ax.text(j, i, f"{mat[i, j]:.1f}\n({accm[i, j]:.1f}%)", ha="center", va="center", fontsize=11,
                    color="white" if mat[i, j] > 0.6 * np.nanmax(mat) else "black")
    ax.set_xticks(range(len(conds)), [f"{k}\n{v}" for k, v in conds])
    ax.set_yticks(range(len(models)), models)
    for xline in (3.5, 6.5):
        ax.axvline(xline, color="black", lw=2)
    fig.colorbar(im, ax=ax, label="Drop from clean (pp)")
    ax.set_title("Accuracy drop from clean in pp (absolute accuracy in parentheses), CV-selected C, seed mean")
    fig.savefig(fig_dir / "drop_heatmap.png", dpi=DPI)
    plt.close(fig)

    # 그림: 클래스별 recall 히트맵 (Clean과 유형 평균)
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 6.5), layout="constrained", squeeze=False)
    for ax, m in zip(axes[0], models):
        t = r_type[r_type.model == m].set_index(["type", "class"])["recall_mean"]
        h = np.array([[t.loc[(k, c)] for k in type_cols] for c in CLASSES])
        im = ax.imshow(h, cmap="viridis", vmin=0, vmax=100, aspect="auto")
        for i in range(10):
            for j in range(len(type_cols)):
                ax.text(j, i, f"{h[i, j]:.0f}", ha="center", va="center", fontsize=11,
                        color="white" if h[i, j] < 55 else "black")
        ax.set_xticks(range(len(type_cols)), [c if c == "clean" else f"{c}\n(avg)" for c in type_cols])
        ax.set_yticks(range(10), CLASSES)
        ax.set_title(m)
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Recall (%)", shrink=0.8)
    fig.suptitle("Per-class recall: clean vs corruption-type average (CV-selected C, seed mean)")
    fig.savefig(fig_dir / "class_recall_heatmap.png", dpi=DPI)
    plt.close(fig)

    # 그림: 손상 예시 (테스트 이미지, 클래스별 1장 중 5장)
    from step5_robustness import corrupt
    from torchvision.datasets import CIFAR10
    test_data = CIFAR10(root=str(project_dir / "data"), train=False, download=False)
    image_order = np.load(project_dir / "results" / out.name.replace("analysis_", "") / "sample_indices.npz")["test"]
    targets = np.asarray(test_data.targets)
    picks = [int(next(i for i in image_order if targets[i] == c)) for c in (0, 1, 3, 7, 8)]
    fig, axes = plt.subplots(len(picks), len(CONDITIONS), figsize=(1.45 * len(CONDITIONS), 1.6 * len(picks)),
                             layout="constrained")
    for i, idx in enumerate(picks):
        img = test_data[idx][0]
        for j, (k, v) in enumerate(CONDITIONS):
            ax = axes[i, j]
            ax.imshow(np.asarray(corrupt(img, k, v, idx)), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title("clean" if k == "clean" else f"{k}\n{v}", fontsize=12)
            if j == 0:
                ax.set_ylabel(CLASSES[targets[idx]], fontsize=12)
    fig.suptitle("Corruptions applied to the 32x32 originals (noise: sigma in 0-255; blur: kernel; dark: minus brightness)",
                 fontsize=13)
    fig.savefig(fig_dir / "corruption_examples.png", dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="robustness_train20000_test10000")
    parser.add_argument("--figdir", default="figures")
    args = parser.parse_args()

    run_dir = project_dir / "results" / args.run
    out = project_dir / "results" / f"analysis_{args.run}"
    fig_dir = project_dir / args.figdir
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    per_seed = pd.read_csv(run_dir / "per_seed.csv", encoding="utf-8-sig")
    pred = pd.read_csv(run_dir / "predictions.csv", encoding="utf-8-sig")
    models = [m for m in MODELS if m in set(pred.model)]
    seeds = sorted(pred.seed.unique().tolist())
    image_order = np.load(run_dir / "sample_indices.npz")["test"]

    # 1) 조건별 정확도 표 (Seed 평균±SD, Drop, Retention) - cv_C와 fixed_C1
    rows = []
    for clf in ("cv_C", "fixed_C1"):
        for model in models:
            ps = per_seed[(per_seed.model == model) & (per_seed.classifier == clf)]
            clean_by_seed = ps[ps.condition == "clean"].set_index("seed")["accuracy_percent"]
            for kind, level in CONDITIONS:
                s = ps[(ps.condition == kind) & (ps.level == level)].set_index("seed")["accuracy_percent"]
                s = s.loc[seeds]
                drop = clean_by_seed.loc[seeds] - s
                ret = 100 * s / clean_by_seed.loc[seeds]
                m, sd = mean_sd(s)
                dm, dsd = mean_sd(drop)
                rm, rsd = mean_sd(ret)
                rows.append({"classifier": clf, "model": model, "condition": kind, "level": level,
                             "acc_mean": m, "acc_sd": sd, "drop_pp_mean": dm, "drop_pp_sd": dsd,
                             "retention_mean": rm, "retention_sd": rsd})
    acc_table = pd.DataFrame(rows)
    acc_table.to_csv(out / "accuracy_table.csv", index=False, encoding="utf-8-sig")

    # 2) mCA per seed
    mca_rows = []
    for clf in ("cv_C", "fixed_C1"):
        for model in models:
            ps = per_seed[(per_seed.model == model) & (per_seed.classifier == clf)]
            for seed in seeds:
                s = ps[ps.seed == seed]
                acc = {(r.condition, int(r.level)): r.accuracy_percent for r in s.itertuples()}
                type_means = {k: float(np.mean([acc[(k, v)] for v in vs])) for k, vs in SEVERITIES.items()}
                mca_rows.append({"classifier": clf, "model": model, "seed": seed,
                                 "clean": acc[("clean", 0)], "mCA": mca_from_acc(acc),
                                 **{f"mean_{k}": v for k, v in type_means.items()}})
    mca = pd.DataFrame(mca_rows)
    mca.to_csv(out / "mca_per_seed.csv", index=False, encoding="utf-8-sig")
    agg = []
    for (clf, model), g in mca.groupby(["classifier", "model"], sort=False):
        row = {"classifier": clf, "model": model}
        for col in ["clean", "mCA", "mean_noise", "mean_blur", "mean_dark"]:
            row[f"{col}_mean"], row[f"{col}_sd"] = mean_sd(g[col])
        row["mCA_retention_mean"], row["mCA_retention_sd"] = mean_sd(100 * g["mCA"] / g["clean"])
        agg.append(row)
    mca_summary = pd.DataFrame(agg)
    mca_summary.to_csv(out / "mca_summary.csv", index=False, encoding="utf-8-sig")

    # 3) 클래스별 recall (cv_C), Seed 평균
    pred["true_id"] = pred["true"].map({c: i for i, c in enumerate(CLASSES)})
    recall = (pred.groupby(["model", "seed", "condition", "level", "true"])["correct"].mean() * 100).reset_index()
    recall_agg = recall.groupby(["model", "condition", "level", "true"])["correct"].agg(["mean", "std"]).reset_index()
    recall_agg.columns = ["model", "condition", "level", "class", "recall_mean", "recall_sd"]
    recall_agg.to_csv(out / "class_recall.csv", index=False, encoding="utf-8-sig")

    # 4) 모델 간 짝지은 비교
    cache = {}

    def getter(model, seed):
        key = (model, seed)
        if key not in cache:
            cache[key] = correctness_matrix(pred, model, seed, image_order)
        return cache[key]

    pairs = list(combinations(models, 2))
    if pairs:
        boot_df, mc_df = paired_compare(pred, pairs, seeds, image_order, "model_a", "model_b", getter)
        boot_df.to_csv(out / "paired_bootstrap_models.csv", index=False, encoding="utf-8-sig")
        mc_df.to_csv(out / "mcnemar_models.csv", index=False, encoding="utf-8-sig")

    # 5) 그림
    colors = {"ResNet50": "#4C72B0", "CLIP": "#DD8452", "DINOv2": "#55A868"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True, layout="constrained")
    cv = acc_table[acc_table.classifier == "cv_C"]
    for ax, (kind, levels) in zip(axes, SEVERITIES.items()):
        for model in models:
            t = cv[cv.model == model].set_index(["condition", "level"])
            pts = [t.loc[("clean", 0)]] + [t.loc[(kind, v)] for v in levels]
            ax.errorbar(range(len(pts)), [p.acc_mean for p in pts], yerr=[p.acc_sd for p in pts],
                        marker="o", capsize=3, label=model, color=colors[model])
        ax.set_xticks(range(len(levels) + 1), ["clean"] + [str(v) for v in levels])
        ax.set_title({"noise": "Gaussian noise (sigma)", "blur": "Gaussian blur (kernel)",
                      "dark": "Darkening (minus brightness)"}[kind])
        ax.axhline(10, color="gray", ls=":", lw=1)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    fig.suptitle(f"Severity curves (CV-selected C, mean ± SD over {len(seeds)} seed(s))")
    fig.savefig(fig_dir / "severity_curves.png", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    cvm = mca_summary[mca_summary.classifier == "cv_C"].set_index("model").loc[models]
    x = np.arange(len(models))
    ax.bar(x - 0.2, cvm["clean_mean"], 0.4, yerr=cvm["clean_sd"], capsize=4, label="Clean", color="#B0B0B0")
    ax.bar(x + 0.2, cvm["mCA_mean"], 0.4, yerr=cvm["mCA_sd"], capsize=4, label="mCA",
           color=[colors[m] for m in models])
    for i, m in enumerate(models):
        ax.text(i - 0.2, cvm.loc[m, "clean_mean"] + 1, f"{cvm.loc[m, 'clean_mean']:.1f}", ha="center")
        ax.text(i + 0.2, cvm.loc[m, "mCA_mean"] + 1, f"{cvm.loc[m, 'mCA_mean']:.1f}", ha="center")
    ax.set_xticks(x, models)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.set_title("Clean accuracy vs mCA (CV-selected C, mean ± SD over seeds)")
    fig.savefig(fig_dir / "mca_bar.png", dpi=DPI)
    plt.close(fig)

    # 대표 혼동행렬: 모델별 clean / noise25 / blur7 / dark80 (Seed 합산, 행 정규화)
    reps = [("clean", 0), ("noise", 25), ("blur", 7), ("dark", 80)]
    fig, axes = plt.subplots(len(models), 4, figsize=(16, 4 * len(models)), layout="constrained", squeeze=False)
    for r, model in enumerate(models):
        for c, (kind, level) in enumerate(reps):
            s = pred[(pred.model == model) & (pred.condition == kind) & (pred.level == level)]
            mat = np.zeros((10, 10))
            np.add.at(mat, (s.true_id.to_numpy(), s.predicted.map({c_: i for i, c_ in enumerate(CLASSES)}).to_numpy()), 1)
            mat = mat / mat.sum(axis=1, keepdims=True)
            ax = axes[r, c]
            im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
            ax.set_title(f"{model} | {kind}{'' if kind == 'clean' else ' ' + str(level)}")
            ax.set_xticks(range(10), CLASSES, rotation=90, fontsize=7)
            ax.set_yticks(range(10), CLASSES, fontsize=7)
            if c == 0:
                ax.set_ylabel("true")
            ax.set_xlabel("predicted")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.5)
    fig.suptitle("Confusion matrices (row-normalized, pooled over seeds, CV-selected C)")
    fig.savefig(fig_dir / "confusion_representative.png", dpi=DPI)
    plt.close(fig)

    extra_outputs(pred, acc_table, recall_agg, models, seeds, out, fig_dir)
    print(f"분석 완료: {out}")
    print(mca_summary.to_string())


if __name__ == "__main__":
    main()
