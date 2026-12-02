# MORNING_REPORT

> You asked for `MORNIG_REPORT.md`; I read that as a typo and used `MORNING_REPORT.md`. Follows TASK_v2.md (takes precedence over TASK.md).

## 1. 한눈에
| 항목 | 내용 |
|---|---|
| 갱신 시각 | 2026-12-02 15:30 |
| 상태 | **모두 완료.** 1부 12:02, 검증 통과, 분석 12:02, 개선 실험 15:06, 개선 분석 15:07. 실행 중인 python 프로세스 없음 |
| 진행률 | 100%. 최종 보고서: REPORT.md |
| 예상 완료 시각 | 완료 |
| 사용자가 할 일 | REPORT.md 검토 후 발표자료 제작 (그림은 figures/, 그림별 메시지와 예상 질문은 REPORT.md 부록) |

## 2. 진행표
| 모델 | 학습 특징 3 Seed | 테스트 12조건 | 검증 | 분석 | 개선 |
|---|---|---|---|---|---|
| ResNet50 | 완료 (C=10, 10, 10) | 완료 | 대기 | 대기 | 대기 |
| CLIP | 완료 (C=10, 10, 10) | 완료 | 대기 | 대기 | 대기 |
| DINOv2 | 완료 (C=1, 10, 1) | 진행 중 (clean 거의 완료) | 대기 | 대기 | 대기 |

## 0. 시작 점검 결과
| 항목 | 결과 |
|---|---|
| 현재 폴더 | `C:\Users\gbhjb\Downloads\vision_project_robustness_ready\vision_project-main` |
| python | `C:\Users\gbhjb\anaconda3\envs\cv\python.exe` (3.11.16) |
| torch / CUDA | 2.15.0+cpu / **CUDA 없음** (i5-11300H, 물리 4코어, torch 4스레드) |
| 디스크 여유 | C: 80GB (data/feature_cache 37MB, 손대지 않음) |
| 원본과 night 사본 차이 | 예측 저장 부분만 다름: cv_C 예측을 모든 Seed에 대해 저장, `seed` 열 추가, 혼동행렬 블록 위치만 이동(조건 동일) |
| `--quick` | **통과** (49초, 기존 캐시 사용. summary.csv가 기존 quick 결과와 같음, predictions.csv에 seed 열 확인) |
| 전원 | 고성능, AC 연결 시 절전·최대 절전 "사용 안 함", 충전기 연결 |
| 그 밖의 패키지 | sklearn 1.9.1, scipy 1.17.1, pandas 3.1.0, transformers 4.57.6. python-pptx 없음(v2에서 PPT를 만들지 않으므로 상관없음) |

## 3. 밤새 있었던 일 (시각순)
| 시각 | 내용 |
|---|---|
| 01:21 | 기존 `results/robustness_quick/`를 `results/robustness_quick_original_backup/`에 복사 (--quick이 같은 폴더를 덮어쓰기 때문) 후 --quick 실행, 통과 |
| 01:22:53 | 전체 실행 시작: 숨김 창의 독립 프로세스 `cmd /c set PYTHONUTF8=1&& python -u step5_robustness_night.py > full_run.log 2>&1` (python PID 1496) |
| 01:25~01:30 | 2부 스크립트 작성(analyze_robustness.py, step6_mixed_training.py, analyze_mixed.py) 후 quick 결과로 시험. step6 quick 시험(DINOv2, 3분) 동안 본 실험과 CPU를 나눠 써서 잠깐 느려짐 |
| 01:31 | TASK_v2.md 받음. 실행 중인 실험은 그대로 두고 v2 지침으로 전환 (SLIDES/PPT 만들지 않음, verify.py 추가) |
| 01:33 | verify.py 작성, quick 결과로 시험 (필수 검사 모두 통과, 예측 쏠림 경고 12개 = quick 100장 기준). analyze_robustness.py에 표4(가장 많이 떨어진 클래스, 혼동 쌍)와 Drop/recall 히트맵, 손상 예시 그림 추가, quick으로 시험 |
| 01:34 | 후속 자동 실행 감시 프로세스 시작: `pipeline_after_night.py --wait-pid 1496` (PID 12196). 1부 종료 → 미완료 시 같은 명령으로 최대 3회 재실행(출력 full_run_retry{n}.log) → verify.py → **검증 통과 시에만** analyze_robustness.py → step6_mixed_training.py → analyze_mixed.py. 진행 기록은 `pipeline.log` |
| 02:19 | 로그 확인: 정상. 선택된 C: ResNet50 seed42 = 10, seed43 = 10 (탐색 범위 끝값 아님). 오류 없음, 로그 진행에 큰 공백 없음(절전 없음) |
| 02:48 | Claude Code가 메모리 부족으로 **로그 확인용 대기 타이머만** 중단함 (실험 아님). 확인 결과 실험(PID 1496)과 감시(PID 12196) 모두 정상 실행 중. 그때 여유 메모리 약 3.6GB/16GB, 실험 프로세스 약 650MB. ResNet50 seed44 C=10 (끝값 아님) |
| 08:48 | 사용자 요청으로 확인: 정상, 오류 없음. 02:48 이후 자동 확인은 멈춰 있었음(메모리 경고 때문). 실험 프로세스 메모리 약 3.1GB로 증가(예측 행을 메모리에 쌓는 구조), 여유 메모리 약 2.6GB. DINOv2가 끝날 때까지 약 1GB 더 늘 것으로 예상(추정) |
| 08:51 | pipeline.log·full_run.log 확인. full_run.log: 오류·Traceback 없음, ResNet50 결과 04:53, CLIP 결과 07:27 저장. pipeline.log: 01:34 "감시 시작" 한 줄뿐(정상, 1부 종료 전이라 다음 단계가 아직 없음). 두 프로세스의 명령줄 확인: 1496 = `step5_robustness_night.py`, 12196 = `pipeline_after_night.py --wait-pid 1496`. 실험 프로세스 메모리 3.1GB(08:48)→4.1GB(08:51), 여유 메모리 2.0GB |
| 12:02 | 1부 종료 감지 → verify.py 통과(returncode 0) → analyze_robustness.py 완료 → step6_mixed_training.py 자동 시작 (pipeline.log) |
| 12:50 | 사용자 요청으로 분석 결과를 읽고 REPORT.md 작성 (개선 실험은 건드리지 않음, 개선 절은 미완료로 표시) |
| 14:55 | 개선 실험 확인: ResNet50(C=10/10/10)·CLIP(C=100/10/10, 끝값 아님) 완료. DINOv2 시작 때 huggingface.co HEAD 요청 연결 끊김 경고 1회, 이후 계속 진행 중(로컬 캐시 사용으로 보임). 중간 결과(검정 전, cv_C Seed 평균): ResNet50 mCA 67.82→79.05(+11.23), Clean 90.98→90.30(−0.68) / CLIP mCA 76.49→83.10(+6.61), Clean 94.43→94.07(−0.36) |
| 15:07 | 개선 실험 완료(DINOv2 C=10/10/10) → analyze_mixed.py 완료 → "파이프라인 끝". 세 모델 모두 사전 기준 충족: ΔmCA +11.23 / +6.61 / +4.21pp, ΔClean −0.68 / −0.36 / −0.19pp (ResNet50 / CLIP / DINOv2) |
| 15:30 | REPORT.md에 개선 전후 절(표5·표6, McNemar, 강도별 변화) 추가, 핵심 결론 갱신 |

코드 변경: step5_robustness_night.py는 **바꾸지 않음**.

### 만든 스크립트 (기존 파일은 수정하지 않음)
| 파일 | 역할 | 출력 |
|---|---|---|
| verify.py | TASK_v2 2절 검증 | results/analysis_robustness_train20000_test10000/verify_report.txt |
| analyze_robustness.py | TASK_v2 3절 분석 (v2의 analyze.py 역할) | results/analysis_robustness_train20000_test10000/*.csv, figures/*.png |
| step6_mixed_training.py | 4절 개선 실험 (v2의 results/improvement 역할) | results/mixed_training_train20000_test10000/, 혼합 특징 캐시 data/feature_cache_mix/ |
| analyze_mixed.py | 개선 전후 비교 | results/analysis_mixed_train20000_test10000/, figures/mixed_vs_baseline.png |
| pipeline_after_night.py | 위 단계를 차례로 자동 실행 | pipeline.log 및 각 단계 .log |

개선 실험 설계 고정 내용(결과를 보기 전에 정함): 클래스마다 학습 이미지의 정확히 25%씩 Clean/Noise/Blur/Dark에 배정, 손상 강도는 평가값에서 균등 무작위, 배정 RNG seed = 7000 + 학습 Seed. 25%로 배정된 Clean 이미지는 1부 Clean 캐시를 재사용.

## 4. 지금까지의 결과 (**중간 결과**: ResNet50·CLIP만, 검증·짝지은 검정 전)
per_seed.csv에서 코드로 계산. 값은 Seed 42/43/44 평균 ± 표본표준편차(%). mCA는 Seed별로 계산한 뒤 평균.

### 표 A. 유형 평균과 mCA (대표: cv_C)
| 모델 | Clean | Noise 평균 | Blur 평균 | Dark 평균 | mCA | mCA/Clean |
|---|---|---|---|---|---|---|
| ResNet50 | 90.98 ± 0.10 | 65.28 ± 0.60 | 50.58 ± 0.50 | 87.60 ± 0.18 | **67.82 ± 0.26** | 74.5% |
| CLIP | 94.43 ± 0.18 | 69.14 ± 0.45 | 68.99 ± 1.32 | 91.34 ± 0.09 | **76.49 ± 0.50** | 81.0% |

보조(fixed C=1): ResNet50 Clean 89.58 ± 0.04, mCA 66.06 ± 0.21 / CLIP Clean 93.77 ± 0.05, mCA 75.27 ± 0.32 → 두 모델의 순위는 cv_C와 같음.

### 표 B. 조건별 정확도, Drop, Retention (cv_C)
| 조건 | ResNet50 정확도 | Drop(pp) | Retention | CLIP 정확도 | Drop(pp) | Retention |
|---|---|---|---|---|---|---|
| clean | 90.98 ± 0.10 | – | – | 94.43 ± 0.18 | – | – |
| noise 5 | 87.29 ± 0.06 | 3.68 | 96.0% | 90.92 ± 0.16 | 3.51 | 96.3% |
| noise 10 | 76.59 ± 0.24 | 14.38 | 84.2% | 81.00 ± 0.33 | 13.43 | 85.8% |
| noise 15 | 62.01 ± 0.52 | 28.96 | 68.2% | 65.54 ± 0.55 | 28.90 | 69.4% |
| noise 25 | 35.20 ± 1.61 | 55.77 | 38.7% | 39.08 ± 1.42 | 55.35 | 41.4% |
| blur 3 | 73.49 ± 0.43 | 17.49 | 80.8% | 83.93 ± 0.30 | 10.50 | 88.9% |
| blur 5 | 51.01 ± 0.72 | 39.97 | 56.1% | 71.52 ± 1.13 | 22.91 | 75.7% |
| blur 7 | 27.24 ± 0.34 | 63.73 | 29.9% | 51.52 ± 2.62 | 42.91 | 54.6% |
| dark 20 | 90.58 ± 0.14 | 0.40 | 99.6% | 94.15 ± 0.07 | 0.29 | 99.7% |
| dark 40 | 89.46 ± 0.12 | 1.52 | 98.3% | 93.11 ± 0.04 | 1.32 | 98.6% |
| dark 60 | 87.05 ± 0.22 | 3.92 | 95.7% | 91.00 ± 0.07 | 3.43 | 96.4% |
| dark 80 | 83.30 ± 0.26 | 7.68 | 91.6% | 87.11 ± 0.22 | 7.33 | 92.2% |

선택된 C: ResNet50 10/10/10, CLIP 10/10/10 (탐색 범위 끝값 없음).
예측 쏠림(한 클래스로 25% 넘게, Seed 중 최댓값): ResNet50 noise25 42.3%, blur5 29.2%, blur7 49.2% / CLIP noise25 30.1%, blur7 39.8%. 어느 클래스로 쏠렸는지는 verify.py와 혼동 쌍 분석에서 확인 예정.

## 5. 초기 해석 (중간, 2개 모델만)
- 관찰: 두 모델 모두 유형 평균으로 Blur에서 가장 많이 떨어지고 Dark에서 가장 적게 떨어짐 (표 A).
- 관찰: CLIP이 Clean(+3.45pp)과 mCA(+8.67pp) 모두 높고, 격차는 Blur에서 가장 큼(blur7: 51.52 vs 27.24). Noise에서는 Drop이 거의 같음(noise25: 55.35 vs 55.77pp) (표 B).
- 아직 말할 수 없는 것: DINOv2를 포함한 순위, 차이의 유의성(paired bootstrap·McNemar), 원인(해상도 처리·학습 데이터 등은 미검증).

## 6. 사용자가 결정할 것
- 지금은 없음.

## 재개 방법 (중단됐을 때)
같은 폴더에서 아래를 실행합니다(캐시를 재사용하므로 끝난 특징은 다시 계산하지 않음). 실행 중인 python이 없는지 먼저 확인하세요.
```
set PYTHONUTF8=1
python -u step5_robustness_night.py > full_run.log 2>&1
```
