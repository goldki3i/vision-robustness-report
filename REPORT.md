# REPORT: 사전학습 인코더의 손상 강건성 비교 (CIFAR-10)

> 작성: 2026-12-02 12:50. **기본 실험(1부)·검증·분석 완료.** 개선 실험(4절)은 **진행 중**이므로 해당 절은 미완료로 표시합니다.
> 모든 수치는 `results/analysis_robustness_train20000_test10000/`의 CSV(원자료: `results/robustness_train20000_test10000/`)에서 가져왔고, 별도 표시가 없으면 대표 분류기(cv_C), Seed 42/43/44 평균 ± 표본표준편차(%)입니다.

## 핵심 결론 3가지
1. **DINOv2 > CLIP > ResNet50 순서가 Clean과 mCA에서 같고, Clean 포함 12개 조건 모두에서 순위가 바뀌지 않았다.**
   Clean 96.83 / 94.43 / 90.98, mCA 83.78 ± 0.08 / 76.49 ± 0.50 / 67.82 ± 0.26 (표1). 모델 쌍의 mCA 차이는 세 Seed 모두 paired bootstrap 95% CI가 0을 포함하지 않고(표3), 조건별 McNemar 108개(3쌍×12조건×3Seed)가 Holm 보정 후 모두 유의(최대 보정 p = 8.1×10⁻⁹).
2. **Clean 격차보다 손상 격차가 더 크다. 특히 Blur에서 차이가 벌어진다.**
   Clean 격차 CLIP−ResNet50 = 3.45pp인데, Blur 평균 격차는 18.41pp(68.99 vs 50.58), blur7에서는 24.28pp(51.52 vs 27.24)(표1·표2, `figures/severity_curves.png`). DINOv2−CLIP 격차도 Clean 2.40pp → Noise 평균 9.72pp, Blur 평균 8.36pp.
3. **세 모델 모두 이 설정에서는 Blur와 Noise에 약하고 Dark(밝기 낮추기)에는 거의 영향을 받지 않으며, 강한 손상에서는 예측이 특정 클래스로 쏠린다.**
   Dark 80에서도 Retention 91.6~95.8%. 반면 ResNet50 blur7은 27.24%(Retention 29.9%)이고 Seed 42·43에서 예측의 47~49%가 'bird'(verify 경고). 가장 흔한 오류는 손상과 무관하게 dog↔cat, 손상 시에는 horse→deer가 추가됨(표4).

## 연구 질문
1. 고정된 사전학습 인코더(ResNet50, CLIP ViT-B/32, DINOv2-small) 위에 선형 분류기를 학습했을 때, 노이즈·블러·어둡게 하기 손상에서 정확도가 얼마나 떨어지는가?
2. Clean 정확도 1위 모델이 mCA에서도 1위인가? 강도에 따라 순위가 바뀌는가?
3. 모델별로 가장 약한 손상 유형과 가장 많이 무너지는 클래스·혼동 쌍은 무엇인가?
4. (개선) 같은 학습 이미지를 손상과 섞어 분류기만 다시 학습하면 Clean을 1pp 넘게 잃지 않고 mCA가 오르는가? → **진행 중**

## 방법
| 항목 | 설정 |
|---|---|
| 데이터 | CIFAR-10. 학습: 클래스당 2,000장(총 20,000), 학습 표본 Seed 42/43/44(Seed마다 다른 학습 이미지). 테스트: 10,000장 전체, 모든 조건·모델·Seed에 같은 이미지 |
| 인코더 (고정) | ResNet50 `IMAGENET1K_V2`(2048차원), CLIP `openai/clip-vit-base-patch32` image_embeds(512), DINOv2 `facebook/dinov2-small` pooler_output(384). 모델별 기본 전처리 사용 |
| 손상 | 32x32 원본에 적용한 뒤 모델 전처리. Gaussian noise σ = 5/10/15/25(0~255 단위, 이미지 인덱스별 고정 난수), Gaussian blur 커널 3/5/7, Dark: 모든 픽셀에서 20/40/60/80 빼기 |
| 분류기 | 특징 L2 정규화 → Logistic Regression(lbfgs). 대표 cv_C: 학습 데이터 5-fold CV로 C ∈ {0.01, 0.1, 1, 10, 100, 1000} 선택. 보조: C=1 고정 |
| 학습 데이터의 손상 | 없음 (Clean만) |
| 주 지표 | mCA = 유형 안에서 강도 평균 → 3유형 같은 비중 평균. Seed별 계산 후 평균 ± 표본표준편차 |
| 보조 지표 | Clean 정확도, 조건별 정확도, Drop(pp) = Clean − 조건, Retention(%) = 조건 / Clean × 100, 클래스별 recall |
| 짝지은 비교 | Seed별, 같은 테스트 이미지 단위. paired bootstrap(이미지 재표집 2,000회) 95% CI, McNemar exact test(불일치 쌍 이항검정), Seed마다 36개 검정(3쌍×12조건)에 Holm 보정 |
| 실행 환경 | CPU(i5-11300H), torch 2.15.0+cpu. 1부 실행 시간 01:22~12:02 (약 10.7시간) |

해석 원칙: 서로 다른 손상 유형의 강도는 단위가 달라 직접 비교하지 않습니다("blur7이 noise25보다 심하다"고 말하지 않음). "유형 평균이 가장 낮다"는 말은 **이번에 고른 강도 범위 안에서**만 성립합니다.

## 검증 결과 (`verify_report.txt`)
- **필수 검사 17개 모두 통과**: summary 72행, per_seed 216행, predictions 1,080,000행. 중복·결측 없음. predictions로 다시 계산한 정확도가 per_seed cv_C와 일치(최대 차이 0.0000pp). summary 평균·SD가 per_seed와 일치. 모든 모델·Seed·조건이 같은 테스트 인덱스를 같은 순서로 사용.
- **강도가 커지는데 정확도가 1pp 넘게 오르는 곳: 없음.**
- **선택된 C**: ResNet50 10/10/10, CLIP 10/10/10, DINOv2 1/10/1 (Seed 42/43/44). **탐색 범위 끝값(0.01, 1000)인 경우 없음.** DINOv2 Seed 42·44는 cv_C와 C=1이 같은 모델.
- **경고 34개 = 예측 쏠림**(한 클래스 예측이 25% 초과). 모두 가장 강한 손상(noise25, blur5, blur7, CLIP fixed_C1 noise15)에서 발생. cv_C 기준: ResNet50 blur7 'bird' 49.2/47.2%(Seed 42/43), 'cat' 37.0%(Seed 44); CLIP blur7 'cat' 32.2~39.8%; ResNet50 noise25 'frog' 42.3/42.0%; DINOv2 noise25 Seed 42만 'frog' 26.0%. 오류가 아니라 손상 때문에 분류기가 무너지는 모습으로 보고 해석에 포함함(오류 분석 참고).

## 기본 결과

### 표1. Clean, 유형 평균, mCA (cv_C)
| 모델 | Clean | Noise 평균 | Blur 평균 | Dark 평균 | **mCA** | mCA/Clean |
|---|---|---|---|---|---|---|
| ResNet50 | 90.98 ± 0.10 | 65.28 ± 0.60 | 50.58 ± 0.50 | 87.60 ± 0.18 | **67.82 ± 0.26** | 74.5 ± 0.3% |
| CLIP | 94.43 ± 0.18 | 69.14 ± 0.45 | 68.99 ± 1.32 | 91.34 ± 0.09 | **76.49 ± 0.50** | 81.0 ± 0.5% |
| DINOv2 | 96.83 ± 0.07 | 78.86 ± 0.17 | 77.35 ± 0.10 | 95.14 ± 0.08 | **83.78 ± 0.08** | 86.5 ± 0.1% |

보조(C=1 고정): mCA ResNet50 66.06 ± 0.21, CLIP 75.27 ± 0.32, DINOv2 83.67 ± 0.16. Clean 89.58 / 93.77 / 96.77. **순위와 결론은 cv_C와 같음.** C=1은 ResNet50 Blur 평균을 2.9pp, CLIP Noise 평균을 2.7pp 낮추는 등 cv_C보다 조금 낮음.

### 표2. 조건별 정확도, Drop(pp), Retention(%) (cv_C)
| 조건 | ResNet50 정확도 | Drop | Ret. | CLIP 정확도 | Drop | Ret. | DINOv2 정확도 | Drop | Ret. |
|---|---|---|---|---|---|---|---|---|---|
| clean | 90.98 ± 0.10 | – | – | 94.43 ± 0.18 | – | – | 96.83 ± 0.07 | – | – |
| noise 5 | 87.29 ± 0.06 | 3.68 | 96.0 | 90.92 ± 0.16 | 3.51 | 96.3 | 95.03 ± 0.07 | 1.79 | 98.2 |
| noise 10 | 76.59 ± 0.24 | 14.38 | 84.2 | 81.00 ± 0.33 | 13.43 | 85.8 | 87.70 ± 0.23 | 9.12 | 90.6 |
| noise 15 | 62.01 ± 0.52 | 28.96 | 68.2 | 65.54 ± 0.55 | 28.90 | 69.4 | 77.37 ± 0.37 | 19.45 | 79.9 |
| noise 25 | 35.20 ± 1.61 | 55.77 | 38.7 | 39.08 ± 1.42 | 55.35 | 41.4 | 55.35 ± 0.15 | 41.48 | 57.2 |
| blur 3 | 73.49 ± 0.43 | 17.49 | 80.8 | 83.93 ± 0.30 | 10.50 | 88.9 | 87.77 ± 0.24 | 9.06 | 90.6 |
| blur 5 | 51.01 ± 0.72 | 39.97 | 56.1 | 71.52 ± 1.13 | 22.91 | 75.7 | 79.66 ± 0.08 | 17.17 | 82.3 |
| blur 7 | 27.24 ± 0.34 | 63.73 | 29.9 | 51.52 ± 2.62 | 42.91 | 54.6 | 64.61 ± 0.20 | 32.21 | 66.7 |
| dark 20 | 90.58 ± 0.14 | 0.40 | 99.6 | 94.15 ± 0.07 | 0.29 | 99.7 | 96.70 ± 0.09 | 0.13 | 99.9 |
| dark 40 | 89.46 ± 0.12 | 1.52 | 98.3 | 93.11 ± 0.04 | 1.32 | 98.6 | 96.14 ± 0.06 | 0.69 | 99.3 |
| dark 60 | 87.05 ± 0.22 | 3.92 | 95.7 | 91.00 ± 0.07 | 3.43 | 96.4 | 94.95 ± 0.03 | 1.87 | 98.1 |
| dark 80 | 83.30 ± 0.26 | 7.68 | 91.6 | 87.11 ± 0.22 | 7.33 | 92.2 | 92.77 ± 0.17 | 4.06 | 95.8 |

(그림: `figures/severity_curves.png`, `figures/drop_heatmap.png`, `figures/mca_bar.png`)

### 표3. 모델 쌍 짝지은 비교 (A − B, pp, paired bootstrap 95% CI)
| 쌍 (A − B) | Seed | Clean 차이 [95% CI] | mCA 차이 [95% CI] |
|---|---|---|---|
| ResNet50 − CLIP | 42 | −3.31 [−3.90, −2.72] | −9.26 [−9.71, −8.82] |
| | 43 | −3.49 [−4.08, −2.91] | −8.09 [−8.53, −7.65] |
| | 44 | −3.57 [−4.15, −2.96] | −8.66 [−9.11, −8.22] |
| ResNet50 − DINOv2 | 42 | −5.76 [−6.31, −5.19] | −16.26 [−16.70, −15.84] |
| | 43 | −6.01 [−6.57, −5.43] | −16.01 [−16.45, −15.60] |
| | 44 | −5.78 [−6.33, −5.22] | −15.62 [−16.06, −15.19] |
| CLIP − DINOv2 | 42 | −2.45 [−2.92, −1.98] | −7.00 [−7.39, −6.63] |
| | 43 | −2.52 [−2.98, −2.04] | −7.92 [−8.31, −7.54] |
| | 44 | −2.21 [−2.68, −1.74] | −6.96 [−7.34, −6.57] |

- 조건별 McNemar(`mcnemar_models.csv`): 모든 쌍·조건·Seed(108개)가 Holm 보정 후 p < 0.05 (가장 큰 보정 p = 8.1×10⁻⁹). 조건별 bootstrap CI도 0을 포함하는 경우가 없음.
- 주의: 테스트가 10,000장이라 작은 차이도 유의해지므로, 유의성보다 **차이의 크기**(위 표의 pp)를 중심으로 해석해야 함.

### 연구 질문에 대한 답
- **Clean 1위가 mCA도 1위인가?** 예. DINOv2가 Clean(96.83)과 mCA(83.78) 모두 1위 (표1, 표3).
- **순위가 뒤바뀌는 강도가 있는가?** 없음. 11개 손상 조건 모두 정확도 순서가 DINOv2 > CLIP > ResNet50 (표2). 다만 **Drop 기준**으로는 CLIP과 ResNet50이 Noise에서 거의 같음(noise25 Drop 55.35 vs 55.77pp, noise15 28.90 vs 28.96pp): CLIP이 Noise에서 앞서는 것은 대부분 Clean 우위가 이어진 결과로 보임(관찰).
- **모델별 가장 약한 손상**(이번 강도 범위의 유형 평균 기준): 세 모델 모두 Blur(50.58 / 68.99 / 77.35)가 가장 낮고, CLIP은 Noise(69.14)와 Blur(68.99)가 거의 같음. 측정한 조건 중 정확도가 가장 낮은 곳은 ResNet50 blur7(27.24), CLIP noise25(39.08), DINOv2 noise25(55.35) (강도 단위가 달라 유형 간 심각도 비교는 아님).

## 오류 분석

### 표4-a. 손상으로 recall이 가장 많이 떨어진 클래스 (Clean recall − 유형 평균 recall, pp)
| 모델 | Noise | Blur | Dark | 가장 덜 떨어진 클래스 (Noise / Blur / Dark) |
|---|---|---|---|---|
| ResNet50 | horse −42.0 (91.8→49.8) | automobile −55.3 (94.7→39.4) | deer −6.9 | frog / bird / truck |
| CLIP | horse −44.3 (95.9→51.6) | frog −48.7 (95.1→46.5) | dog −6.2 | frog / cat / frog |
| DINOv2 | dog −30.3 (94.4→64.1) | dog −34.3 (94.4→60.1) | deer −3.5 | frog / airplane / frog |

### 표4-b. 가장 많은 혼동 쌍 (참 → 예측, 3 Seed 합산, 해당 유형 전체 강도)
| 모델 | Clean | Noise | Blur | Dark |
|---|---|---|---|---|
| ResNet50 | cat→dog (240), dog→cat (238) | horse→deer (3,864), automobile→frog (2,332) | deer→bird (3,781), frog→bird (2,709) | dog→cat (1,239), cat→dog (993) |
| CLIP | dog→cat (180), cat→dog (139) | horse→deer (3,017), dog→cat (2,173) | dog→cat (3,499), frog→cat (2,803) | dog→cat (1,210), cat→dog (585) |
| DINOv2 | dog→cat (135), cat→dog (81) | dog→cat (2,798), horse→deer (2,480) | dog→cat (2,483), horse→deer (1,147) | dog→cat (774), cat→dog (409) |

(그림: `figures/class_recall_heatmap.png`, `figures/confusion_representative.png`; 전체 표: `class_recall_by_type.csv`, `most_dropped_class.csv`, `top_confusion_pairs.csv`)

**관찰**
- dog↔cat은 Clean에서도 가장 흔한 오류이고, 손상 시 더 커짐(세 모델 공통).
- Noise에서 frog recall은 거의 유지되거나(ResNet50 93.8→89.4) 덜 떨어지는 반면 다른 클래스가 frog로 몰림(ResNet50 automobile→frog, verify의 'frog' 쏠림).
- Blur에서 ResNet50은 bird로, CLIP은 cat으로 예측이 쏠림. 이 때문에 ResNet50 Blur의 bird recall(80.5)과 CLIP Blur의 cat recall(87.8)은 높게 남지만, 이는 정확도가 아니라 쏠림의 결과임.
- Dark에서는 클래스별 하락이 모두 7pp 이하.

**가능한 원인 (미검증)**
- 고주파 노이즈의 질감이 frog(얼룩진 피부·배경) 특징과 비슷하게 인코딩될 가능성.
- Blur로 윤곽이 사라지면 형태보다 색·배경 단서가 남아, 하늘·풀 배경의 클래스(bird, deer)나 털 질감의 cat으로 끌려갈 가능성.
- Dark는 픽셀값을 빼는 변환이라 모델 전처리의 정규화 후에도 상대 구조가 대부분 남아 영향이 작을 가능성.
이들은 이번 실험으로 확인하지 않았음.

## 개선 전후 — **미완료 (진행 중)**
- 2026-12-02 12:43 기준 `step6_mixed_training.py`가 실행 중(ResNet50 혼합 학습 특징 추출 단계). 끝나면 `analyze_mixed.py`가 자동 실행되어 `results/analysis_mixed_train20000_test10000/`과 `figures/mixed_vs_baseline.png`를 만듭니다.
- 사전 고정한 설계: 같은 학습 이미지 인덱스에서 클래스마다 정확히 25%씩 Clean/Noise/Blur/Dark로 바꾸고(강도는 평가값에서 균등 무작위, RNG seed 7000+학습 Seed), 인코더 고정, C는 학습 데이터 CV로 선택. 성공 기준: mCA 상승 그리고 Clean 하락 ≤ 1pp. 결과와 상관없이 그대로 보고.
- 학습과 평가의 손상 종류가 같으므로 결과가 좋아도 "처음 보는 손상에 강해졌다"고 해석하지 않습니다.
- 수치는 측정이 끝난 뒤에만 채웁니다.

## 한계
- **차이를 아키텍처 하나의 효과로 볼 수 없음**: 세 인코더는 구조(CNN vs ViT), 사전학습 데이터(ImageNet-1k 지도학습 / 이미지-텍스트 대조학습 / 자기지도 학습), 크기, 특징 차원(2048/512/384)이 모두 다름.
- **선형 분류기만 평가**: 인코더를 미세조정하면 결과가 달라질 수 있음.
- **저해상도 입력**: 32x32 이미지를 224 입력으로 확대해 쓰므로, 고해상도 이미지에서의 강건성과 다를 수 있음. 손상도 32x32에서 적용되어 blur 커널 7은 이미지 크기에 비해 매우 강함.
- **인공 손상 3종, 고른 강도만**: 유형 간 강도는 비교할 수 없고, mCA 값은 고른 강도 범위에 따라 달라짐. 실제 환경의 손상(압축, 움직임 흐림, 조명 색 등)은 포함하지 않음.
- **변동 요인**: Seed는 학습 표본만 바꾸고 테스트 이미지와 손상 난수는 고정. 표준편차는 학습 표본에 따른 변동만 나타냄(Seed 3개라 추정도 거침). bootstrap CI는 테스트 이미지 재표집에 따른 불확실성만 반영.
- **데이터셋 하나**(CIFAR-10).
- verify의 예측 쏠림 경고는 강한 손상에서 분류기가 무너진 결과로 해석했지만, 쏠리는 클래스가 Seed에 따라 바뀌는 경우도 있음(ResNet50 blur7: bird/bird/cat).

## 재현 방법
```
conda activate cv
set PYTHONUTF8=1
python step5_robustness_night.py      # 1부 (CPU 약 10.7시간, 특징 캐시 data/feature_cache)
python verify.py                      # 검증 → results/analysis_robustness_train20000_test10000/verify_report.txt
python analyze_robustness.py          # 표·그림 → results/analysis_robustness_train20000_test10000/, figures/
python step6_mixed_training.py        # 개선 실험 → results/mixed_training_train20000_test10000/
python analyze_mixed.py               # 개선 전후 비교 → results/analysis_mixed_train20000_test10000/
```
동작 확인: `python step5_robustness_night.py --quick`, `python verify.py --run robustness_quick`, `python analyze_robustness.py --run robustness_quick --figdir results/analysis_robustness_quick/figures`.
`step5_robustness_night.py`는 원본 `step5_robustness.py`에서 예측 저장 부분만 바꾼 사본(모든 Seed의 cv_C 예측과 seed 열 저장)이며, 이번 실행에서 코드 수정은 없었음.

## 부록

### 발표에 쓸 그림과 한 문장 메시지 (`figures/`)
| 그림 | 한 문장 메시지 |
|---|---|
| `corruption_examples.png` | 32x32 원본에 노이즈·블러·어둡게 하기를 4/3/4단계로 적용했다. |
| `severity_curves.png` | 강도가 올라갈수록 세 모델 모두 떨어지지만 순서(DINOv2 > CLIP > ResNet50)는 끝까지 유지된다. |
| `mca_bar.png` | Clean 격차(최대 5.9pp)보다 mCA 격차(최대 16.0pp)가 훨씬 크다. |
| `drop_heatmap.png` | 손상 피해는 Blur·Noise에 몰려 있고 Dark는 거의 영향이 없다. ResNet50 blur7은 63.7pp 하락. |
| `class_recall_heatmap.png` | 손상 시 무너지는 클래스가 모델마다 다르다(예: ResNet50 Blur는 automobile·horse가 55pp 넘게, DINOv2는 dog가 가장 많이 하락). |
| `confusion_representative.png` | 강한 손상에서는 예측이 bird·cat·frog 같은 특정 클래스로 쏠린다. |
| `mixed_vs_baseline.png` | (개선 실험 완료 후) 혼합 학습 전후의 mCA·Clean 변화. |

### 예상 질문 5개와 답
1. **Q. 차이가 너무 작은데 유의한가?** — 가장 작은 mCA 차이(CLIP−DINOv2, Seed 44)도 −6.96pp [−7.34, −6.57]이고, 조건별 McNemar 108개가 Holm 보정 후 모두 유의함. 다만 10,000장이라 유의성보다 차이 크기로 판단하는 것이 맞음.
2. **Q. DINOv2가 더 강건한 이유는 ViT 구조 때문인가?** — 단정할 수 없음. CLIP도 ViT인데 DINOv2와 mCA가 7~8pp 차이 나고, 사전학습 방식·데이터·크기가 모두 다름. 이번 실험은 "이 세 체크포인트의 비교"임.
3. **Q. Blur가 Noise보다 더 해롭다고 할 수 있나?** — 아니요. 강도 단위가 달라 유형 간 비교는 하지 않음. "이번에 고른 강도 범위의 평균에서 Blur 정확도가 가장 낮았다"까지만 말할 수 있음.
4. **Q. C를 바꾸면 결론이 달라지나?** — C=1 고정에서도 순위와 결론이 같음(mCA 66.06 / 75.27 / 83.67). CV로 선택한 C는 1 또는 10이고 탐색 범위 끝값이 아님.
5. **Q. Retention만 보면 되지 않나?** — Retention은 Clean이 높을수록 유리하거나 불리할 수 있어서 절대 정확도와 함께 봐야 함. 예: noise25에서 CLIP과 ResNet50의 Drop은 거의 같지만(55.35 vs 55.77pp) 절대 정확도는 39.08 vs 35.20.
