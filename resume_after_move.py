"""이동 후 실험 안전 재개 스크립트.

하는 일 (순서대로, 한 단계라도 실패하면 즉시 멈춤):
  0) 이미 실행 중인 실험/감시 프로세스가 있으면 중단 (이중 실행 방지)
  1) 현재 결과 폴더 백업, 남은 *.tmp.npy 정리, 캐시 파일 무결성 검사(깨진 파일은 격리)
  2) 1부(step5_robustness_night.py)가 미완료면 옵션 없이 전체 재실행 (캐시 재사용)
  3) verify.py  -> 실패 시 멈춤 (분석·개선 실험 진행 안 함)
  4) analyze_robustness.py -> step6_mixed_training.py -> analyze_mixed.py

기존 코드와 full_run.log는 수정하지 않는다. 진행 기록은 resume.log, 각 단계 출력은 resume_*.log.
모델 가중치는 이미 PC에 내려받은 것만 쓰도록 오프라인 모드로 실행한다 (밤사이 쓴 가중치와 동일 보장).
"""
import csv
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "results" / "robustness_train20000_test10000"
CACHES = [ROOT / "data" / "feature_cache", ROOT / "data" / "feature_cache_mix"]
LOG = ROOT / "resume.log"
PY = sys.executable
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
MODELS = ["ResNet50", "CLIP", "DINOv2"]
SEEDS = [42, 43, 44]
EXPECTED_SUMMARY_ROWS = 3 * 12 * 2   # 모델 3 x 조건 12 x 분류기 2


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def running_project_processes():
    pat = ("pipeline_after_night\\.py|step5_robustness_night\\.py|step5_robustness\\.py|verify\\.py|"
           "analyze_robustness\\.py|step6_mixed_training\\.py|analyze_mixed\\.py")
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -in @('python.exe','pythonw.exe') "
          f"-and $_.CommandLine -match '{pat}' -and $_.ProcessId -ne {os.getpid()} }} | "
          "ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout
    return [l for l in out.splitlines() if l.strip()]


def part1_complete():
    try:
        settings = (RUN / "settings.txt").read_text(encoding="utf-8")
        with (RUN / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception as e:  # 파일 없음/깨짐 -> 미완료로 판단
        log(f"1부 결과 확인 불가({e!r}) -> 미완료로 판단")
        return False
    need = [f"{m} seed={s}:" for m in MODELS for s in SEEDS]
    has_all = all(n in settings for n in need)
    models_in = {r.get("model") for r in rows}
    ok = has_all and len(rows) == EXPECTED_SUMMARY_ROWS and models_in == set(MODELS) \
        and all(r.get("drop_pp") not in (None, "") for r in rows)
    log(f"1부 완료 여부: {ok} (summary {len(rows)}/{EXPECTED_SUMMARY_ROWS}행, 모델 {sorted(m for m in models_in if m)})")
    return ok


def prepare():
    # 백업 (원본은 그대로 두고 복사만)
    if RUN.exists():
        dst = ROOT / "results" / f"_backup_before_resume_{STAMP}"
        shutil.copytree(RUN, dst)
        log(f"결과 백업: {dst.name}")
    # 중간에 끊겨 남은 임시 파일 정리
    for c in CACHES:
        for t in c.glob("*.tmp.npy"):
            t.unlink()
            log(f"임시 파일 삭제: {t.name}")
    # 캐시 무결성 검사: 읽을 수 없는 파일은 격리(다시 계산되게 함)
    bad_dir = ROOT / "data" / f"_quarantine_{STAMP}"
    n_ok = 0
    for c in CACHES:
        for p in sorted(c.glob("*.npy")):
            try:
                a = np.load(p, mmap_mode="r")
                assert a.ndim == 2 and a.shape[0] > 0
                assert np.isfinite(np.asarray(a[-1])).all()
                n_ok += 1
            except Exception as e:
                bad_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), bad_dir / p.name)
                log(f"손상된 캐시 격리(다시 계산됨): {p.name} ({e!r})")
    log(f"캐시 검사 통과: {n_ok}개")


def run(script, logname, done_marker=None):
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    logfile = ROOT / logname
    log(f"실행: {script} (출력 {logname})")
    with logfile.open("w", encoding="utf-8") as f:
        rc = subprocess.run([PY, "-u", script], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    text = logfile.read_text(encoding="utf-8", errors="replace")
    ok = rc == 0 and (done_marker is None or done_marker in text)
    log(f"종료: {script} returncode={rc} 성공={ok}")
    if not ok:
        tail = "\n".join(text.replace("\r", "\n").splitlines()[-15:])
        log(f"실패. {logname} 마지막 부분:\n{tail}")
    return ok


def main():
    log("===== 이동 후 재개 시작 =====")
    others = running_project_processes()
    if others:
        log("이미 실행 중인 실험 프로세스가 있어 중단합니다 (이중 실행 방지):\n  " + "\n  ".join(others))
        log("STOP_BEFORE_MOVE.bat 실행 후 다시 시도하세요.")
        return 1
    prepare()

    if not part1_complete():
        if not run("step5_robustness_night.py", f"resume_full_run_{STAMP}.log", "완료:"):
            return 1
        if not part1_complete():
            log("1부 실행은 끝났지만 결과가 완전하지 않습니다. 멈춥니다.")
            return 1

    if not run("verify.py", f"resume_verify_{STAMP}.log"):
        log("검증 실패 -> 분석·개선 실험을 진행하지 않습니다. results/analysis_robustness_train20000_test10000/verify_report.txt 확인")
        return 1
    if not run("analyze_robustness.py", f"resume_analyze_{STAMP}.log"):
        return 1
    if not run("step6_mixed_training.py", f"resume_mixed_{STAMP}.log", "완료:"):
        return 1
    if not run("analyze_mixed.py", f"resume_analyze_mixed_{STAMP}.log"):
        return 1
    log("===== DONE: 전체 완료 =====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
