"""1부 전체 실행이 끝나기를 기다렸다가 후속 단계를 순서대로 실행하는 감시 스크립트 (독립 프로세스용).

순서: (1부 완료 대기, 미완료면 같은 명령으로 최대 3회 재실행) -> verify.py -> analyze_robustness.py
      -> step6_mixed_training.py -> analyze_mixed.py
verify.py가 실패하면 개선 실험으로 넘어가지 않고 멈춘다 (TASK_v2: 원인 확인 전 해석 확정 금지).
모든 진행은 pipeline.log에 시각과 함께 남긴다. 1부의 재실행 출력은 full_run_retry{n}.log로 남긴다(원래 로그 보존).

  python pipeline_after_night.py --wait-pid 1496
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

project_dir = Path(__file__).resolve().parent
LOG = project_dir / "pipeline.log"
PY = sys.executable


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                         encoding="mbcs", errors="replace").stdout
    return "python" in out.lower()


def run(args, logfile):
    env = dict(os.environ, PYTHONUTF8="1")
    with open(project_dir / logfile, "w", encoding="utf-8") as f:
        p = subprocess.run([PY, "-u", *args], cwd=project_dir, stdout=f, stderr=subprocess.STDOUT, env=env)
    return p.returncode


def finished(logfile):
    path = project_dir / logfile
    return path.exists() and "완료:" in path.read_text(encoding="utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid", type=int, required=True)
    args = parser.parse_args()
    log(f"감시 시작: PID {args.wait_pid} 종료 대기")
    while pid_alive(args.wait_pid):
        time.sleep(60)
    log("1부 프로세스 종료 감지")

    ok = finished("full_run.log")
    for n in range(1, 4):
        if ok:
            break
        log(f"full_run.log에 '완료:' 없음 -> 재실행 {n}/3 (출력 full_run_retry{n}.log, 캐시 재사용)")
        rc = run(["step5_robustness_night.py"], f"full_run_retry{n}.log")
        ok = finished(f"full_run_retry{n}.log")
        log(f"재실행 {n} 종료 (returncode={rc}, 완료={ok})")
    if not ok:
        log("1부가 3회 재실행 후에도 완료되지 않음. 중단")
        return

    rc = run(["verify.py"], "verify.log")
    log(f"verify.py 종료 returncode={rc}")
    if rc != 0:
        log("검증 실패 -> 분석·개선 실험을 진행하지 않고 멈춤 (verify.log 확인 필요)")
        return
    rc = run(["analyze_robustness.py"], "analyze.log")
    log(f"analyze_robustness.py 종료 returncode={rc}")
    rc = run(["step6_mixed_training.py"], "mixed_run.log")
    log(f"step6_mixed_training.py 종료 returncode={rc}")
    if rc != 0:
        log("개선 실험 실패 (mixed_run.log 확인). 재실행하면 혼합 캐시를 재사용함")
        return
    rc = run(["analyze_mixed.py"], "analyze_mixed.log")
    log(f"analyze_mixed.py 종료 returncode={rc}")
    log("파이프라인 끝")


if __name__ == "__main__":
    main()
