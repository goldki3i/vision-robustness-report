"""1부 결과 검증 (TASK_v2 2절).

  python verify.py                          # results/robustness_train20000_test10000
  python verify.py --run robustness_quick   # 동작 확인

필수 검사(실패 시 종료코드 1): 행 수, 중복·결측, predictions로 다시 계산한 정확도 = per_seed cv_C,
summary 평균 = per_seed 평균, 모든 모델·Seed·조건의 테스트 인덱스가 같음.
경고(표시만): 강도가 커지는데 정확도가 오르는 곳, 예측 쏠림, C가 탐색 범위 끝값.
결과는 results/analysis_<run>/verify_report.txt 에도 저장.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

project_dir = Path(__file__).resolve().parent
SEVERITIES = {"noise": [5, 10, 15, 25], "blur": [3, 5, 7], "dark": [20, 40, 60, 80]}
CONDITIONS = [("clean", 0)] + [(k, v) for k, vs in SEVERITIES.items() for v in vs]
C_GRID = [0.01, 0.1, 1, 10, 100, 1000]
RISE_PP = 1.0        # 강도 증가 시 Seed 평균 정확도가 이만큼 넘게 오르면 경고
SKEW_SHARE = 25.0    # 한 클래스로 예측이 이 비율(%)을 넘게 쏠리면 경고 (균형이면 10%)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="robustness_train20000_test10000")
    args = parser.parse_args()
    run = project_dir / "results" / args.run
    out = project_dir / "results" / f"analysis_{args.run}"
    out.mkdir(parents=True, exist_ok=True)

    lines, failures, warnings = [], [], []

    def check(ok, msg):
        lines.append(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            failures.append(msg)

    def warn(msg):
        lines.append("WARN " + msg)
        warnings.append(msg)

    summary = pd.read_csv(run / "summary.csv", encoding="utf-8-sig")
    per_seed = pd.read_csv(run / "per_seed.csv", encoding="utf-8-sig")
    pred = pd.read_csv(run / "predictions.csv", encoding="utf-8-sig")
    test_idx = np.load(run / "sample_indices.npz")["test"]
    settings = (run / "settings.txt").read_text(encoding="utf-8")

    models = sorted(per_seed.model.unique())
    seeds = sorted(int(x) for x in per_seed.seed.unique())
    n_test = len(test_idx)
    nm, ns, nc = len(models), len(seeds), len(CONDITIONS)
    lines.append(f"run={args.run} models={models} seeds={seeds} test={n_test}")

    # 1) 행 수
    check(len(summary) == nm * nc * 2, f"summary.csv 행 수 {len(summary)} == {nm * nc * 2}")
    check(len(per_seed) == nm * ns * nc * 2, f"per_seed.csv 행 수 {len(per_seed)} == {nm * ns * nc * 2}")
    check(len(pred) == nm * ns * nc * n_test, f"predictions.csv 행 수 {len(pred):,} == {nm * ns * nc * n_test:,}")

    # 2) 중복·결측
    check(not summary.duplicated(["model", "classifier", "condition", "level"]).any(), "summary 키 중복 없음")
    check(not per_seed.duplicated(["model", "classifier", "seed", "condition", "level"]).any(), "per_seed 키 중복 없음")
    check(not pred.duplicated(["model", "seed", "condition", "level", "image_index"]).any(), "predictions 키 중복 없음")
    check(not summary[["accuracy_mean", "accuracy_std", "drop_pp", "retention_percent"]].isna().any().any(),
          "summary 결측 없음")
    check(not per_seed.isna().any().any(), "per_seed 결측 없음")
    check(not pred.isna().any().any(), "predictions 결측 없음")
    expected_keys = {(m, s, k, v) for m in models for s in seeds for k, v in CONDITIONS}
    got_keys = set(map(tuple, pred[["model", "seed", "condition", "level"]].drop_duplicates().to_numpy().tolist()))
    check(got_keys == expected_keys, f"predictions에 모든 모델·Seed·조건 존재 ({len(got_keys)}/{len(expected_keys)})")

    # 3) predictions 정확도 = per_seed cv_C
    re_acc = (pred.groupby(["model", "seed", "condition", "level"])["correct"].mean() * 100).rename("re")
    ps = per_seed[per_seed.classifier == "cv_C"].set_index(["model", "seed", "condition", "level"])["accuracy_percent"]
    joined = pd.concat([re_acc, ps], axis=1, join="inner")
    max_diff = float((joined["re"] - joined["accuracy_percent"]).abs().max())
    check(len(joined) == nm * ns * nc and max_diff < 0.0015,
          f"predictions 재계산 정확도 = per_seed cv_C (비교 {len(joined)}개, 최대 차이 {max_diff:.4f}pp)")
    pred_true_ok = (pred["correct"] == (pred["true"] == pred["predicted"]).astype(int)).all()
    check(bool(pred_true_ok), "predictions의 correct 열 = (true == predicted)")

    # 4) summary 평균·SD = per_seed
    g = per_seed.groupby(["model", "classifier", "condition", "level"])["accuracy_percent"].agg(["mean", "std"])
    s = summary.set_index(["model", "classifier", "condition", "level"])
    j = s.join(g, how="inner")
    d1 = float((j["accuracy_mean"] - j["mean"]).abs().max())
    d2 = float((j["accuracy_std"] - j["std"].fillna(0)).abs().max())
    check(d1 < 0.002 and d2 < 0.002, f"summary 평균·SD = per_seed (최대 차이 {d1:.4f}, {d2:.4f})")

    # 5) 같은 테스트 인덱스 (순서까지)
    bad = 0
    for key, grp in pred.groupby(["model", "seed", "condition", "level"], sort=False):
        if not np.array_equal(grp["image_index"].to_numpy(), test_idx):
            bad += 1
    check(bad == 0, f"모든 모델·Seed·조건이 sample_indices.npz의 테스트 인덱스(순서 포함)를 사용 (불일치 {bad})")
    true_consistent = pred.groupby("image_index")["true"].nunique().max() == 1
    check(bool(true_consistent), "같은 image_index의 정답 라벨이 모든 행에서 같음")

    # 경고 A) 강도 증가 시 정확도 상승
    for clf in ("cv_C", "fixed_C1"):
        sm = summary[summary.classifier == clf].set_index(["model", "condition", "level"])["accuracy_mean"]
        for m in models:
            for kind, levels in SEVERITIES.items():
                seq = [("clean", 0)] + [(kind, v) for v in levels]
                vals = [sm.loc[(m, *c)] for c in seq]
                for (c0, v0), (c1, v1) in zip(zip(seq, vals), zip(seq[1:], vals[1:])):
                    if v1 - v0 > RISE_PP:
                        warn(f"[{clf}] {m} {kind}: {c0[0]}{c0[1] or ''}→{c1[1]}에서 정확도 {v0:.2f}→{v1:.2f} (+{v1 - v0:.2f}pp)")

    # 경고 B) 예측 쏠림
    sk = per_seed[per_seed.top_predicted_share > SKEW_SHARE]
    for r in sk.itertuples():
        warn(f"[{r.classifier}] {r.model} seed{r.seed} {r.condition}{r.level}: 예측의 {r.top_predicted_share:.1f}%가 '{r.top_predicted_class}'")
    if sk.empty:
        lines.append(f"INFO 예측 쏠림(한 클래스 >{SKEW_SHARE}%) 없음")

    # 경고 C) C 경계값
    chosen = re.findall(r"(\w+) seed=(\d+): selected C=([\d.]+)", settings)
    for m, sd, c in chosen:
        lines.append(f"INFO {m} seed{sd}: C={c}")
        if float(c) in (min(C_GRID), max(C_GRID)):
            warn(f"{m} seed{sd}: 선택된 C={c}가 탐색 범위 끝값")
    check(len(chosen) == nm * ns, f"settings.txt에 선택 C {len(chosen)}개 기록 (기대 {nm * ns})")

    lines.append(f"\n결과: 필수 검사 실패 {len(failures)}개, 경고 {len(warnings)}개")
    text = "\n".join(lines)
    (out / "verify_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
