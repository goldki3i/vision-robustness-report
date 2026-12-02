"""2부 개선 실험: 손상 혼합 학습 (인코더 고정, 로지스틱 회귀만 다시 학습).

설계 (결과를 보기 전에 고정함):
- 기준선: Clean 특징으로만 학습한 Logistic Regression = 1부(step5_robustness_night.py)의 cv_C 결과
- 개선안: 같은 학습 이미지(Seed 42/43/44, 클래스당 2,000장)를 그대로 쓰되, 각 클래스 안에서
  정확히 25%씩 Clean / Noise / Blur / Dark 중 하나로 바꾼다. 강도는 평가 설정값(SEVERITIES)에서
  무작위로 고른다. 배정 난수 Seed = MIX_SEED + 학습 Seed (고정).
- C는 학습 데이터 5-fold 교차검증으로만 선택 (1부와 같은 fit_classifiers 사용)
- 평가: 1부와 같은 테스트 10,000장 x 12조건 (1부 캐시 재사용)
- 혼합 학습 특징 캐시는 data/feature_cache_mix/ 에 별도 이름으로 저장 (기존 캐시는 건드리지 않음)
- 주의: 학습과 평가의 손상 종류가 같으므로 '미학습 손상에 대한 강건성'을 측정하는 실험이 아니다.

  python step6_mixed_training.py --quick --models DINOv2   # 동작 확인
  python step6_mixed_training.py                           # 본 실험
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import normalize
from torchvision.datasets import CIFAR10

from step3_evaluate import MODEL_WEIGHTS, SEED, load_encoder, project_dir, select_indices
from step5_robustness import (C_GRID, CONDITIONS, SEVERITIES, TEST_PER_CLASS, TRAIN_PER_CLASS, TRAIN_SEEDS,
                              corrupt, fit_classifiers, get_features, write_csv)

MIX_SEED = 7000
MIX_KINDS = ["clean", "noise", "blur", "dark"]
MIX_CACHE_VERSION = "mix1"


def assign_corruptions(targets_of_idx, seed):
    """클래스별로 정확히 1/4씩 4개 조건에 배정하고, 손상 강도는 평가 설정값에서 무작위."""
    rng = np.random.default_rng(MIX_SEED + seed)
    kinds = np.empty(len(targets_of_idx), dtype=object)
    levels = np.zeros(len(targets_of_idx), dtype=np.int64)
    for c in range(10):
        pos = np.flatnonzero(targets_of_idx == c)
        pos = rng.permutation(pos)
        for part, kind in zip(np.array_split(pos, 4), MIX_KINDS):
            kinds[part] = kind
            if kind != "clean":
                levels[part] = rng.choice(SEVERITIES[kind], size=len(part))
    return kinds, levels


def get_mix_features(cache_dir, model, dataset, indices, kind, level, encoder_fn, batch_size):
    """(kind, level) 손상을 적용한 학습 이미지 특징. 인덱스는 정렬된 고유값."""
    indices = np.asarray(indices, dtype=np.int64)
    h = hashlib.md5(indices.tobytes()).hexdigest()[:12]
    path = cache_dir / f"{MIX_CACHE_VERSION}_{model}_train_{kind}{level}_{h}.npy"
    if path.exists():
        print(f"  혼합 캐시 사용: {path.name}", flush=True)
        return np.load(path)
    encoder = encoder_fn()
    chunks = []
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        images = [corrupt(dataset[int(i)][0], kind, level, int(i)) for i in batch]
        with torch.inference_mode():
            chunks.append(encoder(images).cpu().numpy())
        done = min(start + batch_size, len(indices))
        print(f"\r  {model} mix-train {kind}{level}: {done:,}/{len(indices):,}", end="", flush=True)
    print()
    feats = normalize(np.concatenate(chunks, axis=0), norm="l2")
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, feats)
    tmp.replace(path)
    return feats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--models", nargs="+", default=list(MODEL_WEIGHTS), choices=list(MODEL_WEIGHTS))
    args = parser.parse_args()

    tpc = 200 if args.quick else TRAIN_PER_CLASS
    test_pc = 10 if args.quick else TEST_PER_CLASS
    seeds = TRAIN_SEEDS[:1] if args.quick else TRAIN_SEEDS
    tag = "quick" if args.quick else f"train{tpc * 10}_test{test_pc * 10}"
    out = project_dir / "results" / f"mixed_training_{tag}"
    base_run = project_dir / "results" / ("robustness_quick" if args.quick else f"robustness_{tag}")
    cache = project_dir / "data" / "feature_cache"
    mix_cache = project_dir / "data" / "feature_cache_mix"
    out.mkdir(parents=True, exist_ok=True)
    mix_cache.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 64 if device.type == "cuda" else 16
    train_data = CIFAR10(root=str(project_dir / "data"), train=True, download=False)
    test_data = CIFAR10(root=str(project_dir / "data"), train=False, download=False)
    classes = test_data.classes
    train_targets = np.asarray(train_data.targets)
    test_idx = select_indices(test_data, test_pc, SEED + 1)
    y_test = np.asarray(test_data.targets)[test_idx]
    train_sets = {s: select_indices(train_data, tpc, s) for s in seeds}

    # 1부와 같은 표본인지 확인
    saved = np.load(base_run / "sample_indices.npz")
    assert np.array_equal(saved["test"], test_idx), "테스트 인덱스가 1부와 다름"
    for s, idx in train_sets.items():
        assert np.array_equal(saved[f"train_seed{s}"], idx), f"학습 인덱스(seed {s})가 1부와 다름"

    # 배정표
    assignments, assign_rows = {}, []
    for s, idx in train_sets.items():
        kinds, levels = assign_corruptions(train_targets[idx], s)
        assignments[s] = (kinds, levels)
        assign_rows.extend({"seed": s, "image_index": int(i), "class": classes[int(train_targets[i])],
                            "kind": k, "level": int(l)} for i, k, l in zip(idx, kinds, levels))
    write_csv(out / "train_assignment.csv", assign_rows)

    per_seed, summary, predictions, chosen = [], [], [], []
    for model in args.models:
        print(f"\n========== {model} (mixed training) ==========", flush=True)
        loaded = []

        def encoder_fn():
            if not loaded:
                loaded.append(load_encoder(model, device))
            return loaded[0]

        def lazy(images):  # 캐시가 없을 때만 인코더를 불러온다
            return encoder_fn()(images)

        # 손상 조건별로 필요한 학습 이미지 (Seed 간 중복 제거)
        needed = {}
        for s, idx in train_sets.items():
            kinds, levels = assignments[s]
            for i, k, l in zip(idx, kinds, levels):
                if k != "clean":
                    needed.setdefault((k, int(l)), set()).add(int(i))
        feats = {}
        for (k, l) in sorted(needed):
            uniq = np.array(sorted(needed[(k, l)]), dtype=np.int64)
            f = get_mix_features(mix_cache, model, train_data, uniq, k, l, encoder_fn, batch_size)
            feats[(k, l)] = {int(i): row for i, row in zip(uniq, f)}

        classifiers = {}
        for s, idx in train_sets.items():
            clean_x = get_features(cache, model, f"train_seed{s}", train_data, idx, "clean", 0,
                                   lazy, batch_size)
            kinds, levels = assignments[s]
            x = clean_x.copy()
            for p, (i, k, l) in enumerate(zip(idx, kinds, levels)):
                if k != "clean":
                    x[p] = feats[(k, int(l))][int(i)]
            y = train_targets[idx]
            classifiers[s] = fit_classifiers(x, y)
            c = classifiers[s]["cv_C"][1]
            note = " (C_GRID 경계값)" if c in (min(C_GRID), max(C_GRID)) else ""
            chosen.append(f"{model} seed={s}: selected C={c}{note}")
            print(chosen[-1], flush=True)

        for kind, level in CONDITIONS:
            x_test = get_features(cache, model, "test", test_data, test_idx, kind, level,
                                  lazy, batch_size)
            for clf_name in ("fixed_C1", "cv_C"):
                accs = []
                for s in seeds:
                    pred = classifiers[s][clf_name][0].predict(x_test)
                    acc = 100 * float((pred == y_test).mean())
                    accs.append(acc)
                    per_seed.append({"model": model, "classifier": clf_name, "seed": s,
                                     "condition": kind, "level": level, "accuracy_percent": round(acc, 3)})
                    if clf_name == "cv_C":
                        predictions.extend({
                            "model": model, "seed": s, "condition": kind, "level": level,
                            "image_index": int(i), "true": classes[int(t)], "predicted": classes[int(p)],
                            "correct": int(t == p)} for i, t, p in zip(test_idx, y_test, pred))
                summary.append({"model": model, "classifier": clf_name, "condition": kind, "level": level,
                                "accuracy_mean": float(np.mean(accs)),
                                "accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0})
        write_csv(out / "summary.csv", summary)
        write_csv(out / "per_seed.csv", per_seed)
        write_csv(out / "predictions.csv", predictions)
        np.savez(out / "sample_indices.npz", test=test_idx, **{f"train_seed{s}": i for s, i in train_sets.items()})
        settings = [
            f"Models: {args.models}", f"Train per class: {tpc}", f"Test total: {test_pc * 10}",
            f"Train seeds: {seeds}", f"Mix kinds: {MIX_KINDS} (exactly 25% per class each)",
            f"Mix levels: uniform from {SEVERITIES}", f"Mix assignment RNG seed: {MIX_SEED}+train seed",
            "Encoder frozen; logistic regression retrained; C by 5-fold CV on training data only",
            f"Baseline: {base_run.name} (cv_C, clean-only training)", *chosen,
        ]
        (out / "settings.txt").write_text("\n".join(settings) + "\n", encoding="utf-8")
    print(f"\n완료: {out}", flush=True)


if __name__ == "__main__":
    main()
