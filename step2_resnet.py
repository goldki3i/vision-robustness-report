from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.models import resnet50, ResNet50_Weights


# 1. 프로젝트 폴더 설정
project_dir = Path(__file__).resolve().parent
result_dir = project_dir / "results"
result_dir.mkdir(exist_ok=True)


# 2. 사용할 장치 확인
# NVIDIA GPU를 사용할 수 있으면 GPU, 아니면 CPU 사용
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("사용 장치:", device, flush=True)


# 3. CIFAR-10 테스트 데이터 불러오기
print("1/4: CIFAR-10 확인 중...", flush=True)

dataset = CIFAR10(
    root=str(project_dir / "data"),
    train=False,
    download=True,
)


# 4. 사전학습 ResNet50 불러오기
# 처음 실행할 때 모델 가중치를 다운로드합니다.
print("2/4: ResNet50 준비 중...", flush=True)

weights = ResNet50_Weights.IMAGENET1K_V2
model = resnet50(weights=weights)

# 기존 분류층을 제거하고 이미지 특징을 출력하도록 변경
model.fc = nn.Identity()

model = model.to(device)
model.eval()

# 해당 가중치에 맞는 크기 변환과 정규화
preprocess = weights.transforms()


# 5. 이미지 5장을 모델 입력으로 변환
print("3/4: 이미지 5장 전처리 중...", flush=True)

sample_indices = [0, 1, 2, 3, 4]
inputs = []
labels = []

for index in sample_indices:
    image, label = dataset[index]
    inputs.append(preprocess(image))
    labels.append(label)

batch = torch.stack(inputs).to(device)

print("모델 입력 크기:", tuple(batch.shape), flush=True)


# 6. 특징 추출
print("4/4: 이미지 특징 추출 중...", flush=True)

with torch.inference_mode():
    features = model(batch)

features = features.cpu().numpy()

print("특징 배열 크기:", features.shape)

for index, label in zip(sample_indices, labels):
    print(
        f"이미지 번호 {index}: "
        f"정답 = {dataset.classes[label]}"
    )


# 7. 결과 저장
output_path = result_dir / "resnet50_sample_features.npz"

np.savez(
    output_path,
    features=features,
    labels=np.array(labels),
    indices=np.array(sample_indices),
)

print("ResNet50 특징 추출 완료!")
print("결과 저장 위치:", output_path)