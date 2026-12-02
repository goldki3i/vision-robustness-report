# 이미지 손상 환경에서 사전학습 모델 강건성 비교

## 현재 진행 상황
- CIFAR-10 원본에 가우시안 노이즈(sigma=25), 블러(5x5), 밝기 감소(-40) 적용
- 사전학습 ResNet50(IMAGENET1K_V2) 특징 추출, L2 정규화
- 깨끗한 학습 이미지 200장으로 로지스틱 회귀 학습
- 별도 테스트 이미지 100장을 동일 조건으로 평가

| 조건 | 정확도 | 원본 대비 하락 |
|---|---:|---:|
| 원본 | 79% | 0%p |
| 노이즈 | 31% | 48%p |
| 블러 | 37% | 42%p |
| 밝기 감소 | 77% | 2%p |

소규모 예비 실험 결과이며 전체 데이터 성능을 의미하지 않습니다.
위 표는 기존 ResNet50 예비 실험 기록입니다. 아래 비교 스크립트에서 세 모델을 함께 평가할 수 있습니다.

## 설치와 실행
Anaconda Prompt에서 사용할 환경을 활성화하고 실행합니다.

```text
python -m pip install -r requirements.txt
spyder
```

Spyder에서 아래 파일을 열어 F5로 실행합니다.
1. main.py: CIFAR-10 전처리 비교 그림 생성
2. step2_resnet.py: 이미지 5장의 특징 추출 확인
3. step3_evaluate.py: 분류기 학습, 손상별 정확도 평가 및 결과 저장

4. step4_compare_models.py: 기존 소규모 비교 실험
5. step5_robustness.py: 개선된 전체 강건성 실험(학습 20,000장, 테스트 10,000장)

세 모델 비교에서는 같은 CIFAR-10 학습·테스트 표본과 네 가지 테스트 조건을 사용합니다.
모델마다 권장 입력 전처리를 적용하고, 추출한 특징에 L2 정규화를 적용합니다.
모델마다 깨끗한 학습 사진으로 동일 설정의 로지스틱 회귀를 하나씩 학습합니다.
새 강건성 실험의 기본 설정은 학습 20,000장(클래스당 2,000장), 테스트 10,000장(테스트셋 전체), 학습 표본 seed 42/43/44입니다. 노이즈·블러·밝기 감소를 여러 강도로 평가합니다. 자세한 원리와 결과 해석은 `EXPERIMENT_GUIDE.md`를 참고하세요.
이전 1,000장 결과는 `results/model_comparison_train_1000`, 200장 결과는 `results/model_comparison`에서 확인할 수 있습니다.
모델별 하위 폴더에는 표본 번호, 정확도, 개별 예측, 설정과 그래프가 저장됩니다.

개선된 본 실험은 다음 순서로 실행합니다.

```bash
python step5_robustness.py --quick
python step5_robustness.py
```

Quick은 동작 확인용이며 실제 분석에는 본 실험 결과를 사용하세요. 결과는 `results/robustness_train20000_test10000`에 저장됩니다. GPU 메모리가 부족하면 `--batch-size 8`처럼 낮춰 실행합니다. 첫 실행에는 CIFAR-10과 모델 가중치를 다운로드하므로 인터넷이 필요합니다.
파일을 실행할 Python 환경에 패키지가 설치되어 있어야 합니다.
결과는 results 폴더에 저장됩니다. 같은 설정으로 재실행하면 기존 결과를 덮어씁니다.
확대 실험 시 샘플 수를 변경하고 새 결과 폴더를 사용하세요.

## 팀 협업 방법
1. GitHub Desktop에서 저장소 Clone
2. 작업 전에 main에서 Fetch origin 및 Pull origin
3. Branch > New branch로 feature/작업명 브랜치 생성
4. Clone한 폴더의 파일을 Spyder에서 수정하고 실행 확인
5. Desktop에서 변경 확인 후 Commit, Publish branch 또는 Push origin
6. Create Pull Request로 변경 내용과 실행 결과 공유
7. 팀원 검토 후 main에 Merge
8. 다른 팀원은 main으로 이동하여 Pull origin

파일 저장만으로 GitHub에 공유되지 않습니다. Commit과 Push가 필요합니다.
동시에 같은 파일을 수정할 때는 담당 부분을 미리 정하세요.
데이터, 모델 가중치, 특징 캐시는 공유 대상에서 제외합니다.

## 남은 작업
- 전체 강건성 실험 실행 및 결과 검증
- 원본 정확도와 학습량 포화 여부 확인
- 여러 손상 강도와 반복 표본 결과 해석
- 중간 발표에 전처리 그림, 실제 결과 그래프, 원리와 한계 반영

## 참조
- https://www.cs.toronto.edu/~kriz/cifar.html
- https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html
- https://github.com/openai/CLIP
- https://github.com/facebookresearch/dinov2
