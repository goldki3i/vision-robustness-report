"""CIFAR-10 손상 환경 강건성 비교 실험.

기본 실행: 클래스당 학습 2,000장(총 20,000장), 테스트 전체 10,000장,
학습 표본 seed 42/43/44, 세 모델(ResNet50/CLIP/DINOv2).

실행 예시:
  python step5_robustness.py --quick
  python step5_robustness.py
  python step5_robustness.py --train-per-class 1000
  python step5_robustness.py --models ResNet50 CLIP
  python step5_robustness.py --batch-size 8

첫 실행에는 CIFAR-10 및 사전학습 가중치 다운로드가 필요합니다.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import normalize
from torchvision.datasets import CIFAR10

from step3_evaluate import MODEL_WEIGHTS, SEED, load_encoder, project_dir, select_indices

# 기본 실험 규모
TRAIN_PER_CLASS = 2000
TEST_PER_CLASS = 1000  # CIFAR-10 테스트셋 전체: 1,000장 × 10개 클래스
TRAIN_SEEDS = [42, 43, 44]
C_GRID = [0.01, 0.1, 1, 10, 100, 1000]
CACHE_VERSION = "v2"

# 노이즈 sigma는 픽셀 밝기(0~255) 단위의 가우시안 표준편차
SEVERITIES = {
    "noise": [5, 10, 15, 25],
    "blur": [3, 5, 7],
    "dark": [20, 40, 60, 80],  # 픽셀값에서 뺄 밝기량
}
CONDITIONS = [("clean", 0)] + [
    (kind, level) for kind, levels in SEVERITIES.items() for level in levels
]


def corrupt(image, kind, level, index):
    """동일한 이미지 인덱스에는 강도별로 재현 가능한 노이즈를 적용."""
    x = np.asarray(image).astype(np.uint8)
    if kind == "noise":
        rng = np.random.default_rng(SEED + int(index))
        noise = rng.normal(loc=0.0, scale=float(level), size=x.shape)
        x = np.clip(x.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif kind == "blur":
        # 홀수 커널 크기의 가우시안 저역통과 필터
        x = cv2.GaussianBlur(x, (int(level), int(level)), sigmaX=0)
    elif kind == "dark":
        x = np.clip(x.astype(np.int16) - int(level), 0, 255).astype(np.uint8)
    elif kind != "clean":
        raise ValueError(f"알 수 없는 손상 조건: {kind}")
    return Image.fromarray(x)


def get_features(cache_dir, model, split, dataset, indices, kind, level, encoder, batch_size):
    # 버전·모델·split·손상조건·표본 인덱스를 캐시 키에 포함
    index_hash = hashlib.md5(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()[:12]
    cache_name = f"{CACHE_VERSION}_{model}_{split}_{kind}{level}_{index_hash}.npy"
    path = cache_dir / cache_name
    if path.exists():
        print(f"  캐시 사용: {cache_name}", flush=True)
        return np.load(path)

    chunks = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        images = [corrupt(dataset[int(i)][0], kind, level, int(i)) for i in batch_indices]
        with torch.inference_mode():
            chunks.append(encoder(images).cpu().numpy())
        done = min(start + batch_size, len(indices))
        print(f"\r  {model} {split} {kind}{level}: {done:,}/{len(indices):,}", end="", flush=True)
    print()
    features = normalize(np.concatenate(chunks, axis=0), norm="l2")
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, features)
    temp.replace(path)
    return features


def fit_classifiers(x, y):
    """고정 C=1과 5-fold CV로 선택한 C 모델을 모두 반환."""
    fixed = LogisticRegression(C=1.0, max_iter=5000, solver="lbfgs").fit(x, y)
    cv = GridSearchCV(
        LogisticRegression(max_iter=5000, solver="lbfgs"),
        {"C": C_GRID},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        scoring="accuracy",
        n_jobs=1,
        refit=True,
    ).fit(x, y)
    return {"fixed_C1": (fixed, 1.0), "cv_C": (cv.best_estimator_, float(cv.best_params_["C"]))}


def wilson(correct, total, z=1.96):
    p = correct / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denom
    return 100 * (center - half), 100 * (center + half)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(summary, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True, layout="constrained")
    for ax, (kind, levels) in zip(axes, SEVERITIES.items()):
        for model in MODEL_WEIGHTS:
            rows = {(r["condition"], int(r["level"])): r for r in summary
                    if r["model"] == model and r["classifier"] == "cv_C"}
            if ("clean", 0) not in rows:
                continue
            points = [rows[("clean", 0)]] + [rows[(kind, v)] for v in levels]
            ax.errorbar(range(len(points)), [p["accuracy_mean"] for p in points],
                        yerr=[p["accuracy_std"] for p in points], marker="o", capsize=3, label=model)
        ax.set_xticks(range(len(levels) + 1), ["clean"] + [str(v) for v in levels])
        ax.set_title(kind)
        ax.set_xlabel("severity")
        ax.axhline(10, color="gray", linestyle=":", linewidth=1)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    fig.suptitle("Error bars = standard deviation across training seeds (not 95% CI)")
    fig.savefig(out / "severity_curves.png", dpi=160)
    plt.close(fig)


def plot_confusion(matrices, classes, model, out):
    cols = 4
    rows_count = (len(matrices) + cols - 1) // cols
    fig, axes = plt.subplots(rows_count, cols, figsize=(16, 4 * rows_count), layout="constrained")
    axes = np.asarray(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, ((kind, level), matrix) in zip(axes, matrices.items()):
        ax.axis("on")
        row_sums = matrix.sum(axis=1, keepdims=True)
        share = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)
        im = ax.imshow(share, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(f"{kind} {level}" if kind != "clean" else "clean")
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
        ax.set_yticks(range(len(classes)), classes, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.5)
    fig.suptitle(f"{model}: confusion matrices (CV-selected C, first seed)")
    fig.savefig(out / f"confusion_{model.lower()}.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="CIFAR-10 robustness evaluation")
    parser.add_argument("--quick", action="store_true", help="테스트 100장/seed 1개로 동작 확인")
    parser.add_argument("--train-per-class", type=int, default=TRAIN_PER_CLASS,
                        help="클래스당 학습 이미지 수 (기본 2000)")
    parser.add_argument("--test-per-class", type=int, default=TEST_PER_CLASS,
                        help="클래스당 테스트 이미지 수 (기본 1000=테스트 전체)")
    parser.add_argument("--models", nargs="+", default=list(MODEL_WEIGHTS), choices=list(MODEL_WEIGHTS))
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    if not 1 <= args.train_per_class <= 5000:
        parser.error("--train-per-class는 1~5000이어야 합니다.")
    if not 1 <= args.test_per_class <= 1000:
        parser.error("--test-per-class는 1~1000이어야 합니다.")

    test_per_class = 10 if args.quick else args.test_per_class
    seeds = TRAIN_SEEDS[:1] if args.quick else TRAIN_SEEDS
    train_per_class = min(args.train_per_class, 200) if args.quick else args.train_per_class
    total_train = train_per_class * 10
    total_test = test_per_class * 10
    out = project_dir / "results" / ("robustness_quick" if args.quick else f"robustness_train{total_train}_test{total_test}")
    cache = project_dir / "data" / "feature_cache"
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size or (64 if device.type == "cuda" else 16)
    print(f"장치: {device} | batch size: {batch_size}", flush=True)

    train_data = CIFAR10(root=str(project_dir / "data"), train=True, download=True)
    test_data = CIFAR10(root=str(project_dir / "data"), train=False, download=True)
    classes = test_data.classes
    test_idx = select_indices(test_data, test_per_class, SEED + 1)
    y_test = np.asarray(test_data.targets)[test_idx]
    train_sets = {s: select_indices(train_data, train_per_class, s) for s in seeds}
    np.savez(out / "sample_indices.npz", test=test_idx,
             **{f"train_seed{s}": idx for s, idx in train_sets.items()})

    summary, per_seed, predictions, chosen = [], [], [], []
    for model in args.models:
        print(f"\n========== {model} =========", flush=True)
        loaded = []

        def get_encoder():
            if not loaded:
                loaded.append(load_encoder(model, device))
            return loaded[0]

        classifiers = {}
        for seed, idx in train_sets.items():
            x_train = get_features(cache, model, f"train_seed{seed}", train_data, idx,
                                   "clean", 0, get_encoder(), batch_size)
            y_train = np.asarray(train_data.targets)[idx]
            classifiers[seed] = fit_classifiers(x_train, y_train)
            c_value = classifiers[seed]["cv_C"][1]
            note = " (C_GRID 경계값: 범위 확장 검토)" if c_value in (min(C_GRID), max(C_GRID)) else ""
            chosen.append(f"{model} seed={seed}: selected C={c_value}{note}")
            print(chosen[-1], flush=True)
            del x_train

        model_matrices = {}
        for kind, level in CONDITIONS:
            x_test = get_features(cache, model, "test", test_data, test_idx,
                                  kind, level, get_encoder(), batch_size)
            for clf_name in ("fixed_C1", "cv_C"):
                accuracies = []
                for seed in seeds:
                    clf = classifiers[seed][clf_name][0]
                    pred = clf.predict(x_test)
                    correct = int((pred == y_test).sum())
                    low, high = wilson(correct, len(y_test))
                    accuracy = 100 * correct / len(y_test)
                    accuracies.append(accuracy)
                    top = np.bincount(pred, minlength=10)
                    per_seed.append({
                        "model": model, "classifier": clf_name, "seed": seed,
                        "condition": kind, "level": level,
                        "accuracy_percent": round(accuracy, 3),
                        "ci95_low": round(float(low), 3), "ci95_high": round(float(high), 3),
                        "top_predicted_class": classes[int(top.argmax())],
                        "top_predicted_share": round(100 * float(top.max()) / len(pred), 3),
                    })
                    if clf_name == "cv_C":
                        # 짝지은 비교를 위해 모든 seed의 예측을 저장
                        predictions.extend({
                            "model": model, "seed": seed, "condition": kind, "level": level,
                            "image_index": int(i), "true": classes[int(t)],
                            "predicted": classes[int(p)], "correct": int(t == p),
                        } for i, t, p in zip(test_idx, y_test, pred))
                    if clf_name == "cv_C" and seed == seeds[0]:
                        matrix = np.zeros((10, 10), dtype=np.int64)
                        np.add.at(matrix, (y_test, pred), 1)
                        model_matrices[(kind, level)] = matrix
                summary.append({
                    "model": model, "classifier": clf_name, "condition": kind, "level": level,
                    "accuracy_mean": float(np.mean(accuracies)),
                    "accuracy_std": float(np.std(accuracies, ddof=1)) if len(accuracies) > 1 else 0.0,
                })
            del x_test
            write_csv(out / "summary.csv", summary)
            write_csv(out / "per_seed.csv", per_seed)
            write_csv(out / "predictions.csv", predictions)

        plot_confusion(model_matrices, classes, model, out)

        # 각 모델에 대해 clean 대비 하락폭과 유지율 계산
        for row in summary:
            if row["model"] == model:
                clean = next(r["accuracy_mean"] for r in summary
                             if r["model"] == model and r["condition"] == "clean"
                             and r["classifier"] == row["classifier"])
                row["drop_pp"] = clean - row["accuracy_mean"]
                row["retention_percent"] = 100 * row["accuracy_mean"] / clean if clean else float("nan")
        write_csv(out / "summary.csv", summary)
        write_csv(out / "per_seed.csv", per_seed)
        write_csv(out / "predictions.csv", predictions)
        plot_curves(summary, out)

        settings = [
            f"Models: {args.models}", f"Weights: { {m: MODEL_WEIGHTS[m] for m in args.models} }",
            f"Train per class: {train_per_class}", f"Train total: {total_train}",
            f"Test per class: {test_per_class}", f"Test total: {total_test}",
            f"Train seeds: {seeds}", f"Severities: {SEVERITIES}", f"C grid: {C_GRID}",
            "Training images: clean only; frozen pretrained encoder + logistic regression",
            "Feature normalization: L2", "Error bars: standard deviation across training seeds",
            f"torch: {torch.__version__}", f"Device: {device}", f"Batch size: {batch_size}",
            *chosen,
        ]
        (out / "settings.txt").write_text("\n".join(settings) + "\n", encoding="utf-8")

    print(f"\n완료: {out}", flush=True)
    print("summary.csv, per_seed.csv, predictions.csv, settings.txt, severity_curves.png 및 confusion 그래프를 확인하세요.")


if __name__ == "__main__":
    main()
