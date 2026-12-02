from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision.datasets import CIFAR10


# 1. 저장할 폴더 설정
project_dir = Path(__file__).resolve().parent

data_dir = project_dir / "data"
result_dir = project_dir / "results"

result_dir.mkdir(exist_ok=True)


# 2. CIFAR-10 테스트 데이터 불러오기
# 처음 실행할 때만 다운로드합니다.
print("CIFAR-10 데이터를 준비하고 있습니다.")

dataset = CIFAR10(
    root=str(data_dir),
    train=False,
    download=True,
)

print("테스트 이미지 수:", len(dataset))
print("클래스 이름:", dataset.classes)


# 3. 이미지 손상 함수
def add_noise(image, sigma=25, seed=42):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, image.shape)

    result = image.astype(np.float32) + noise
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_blur(image, kernel_size=5):
    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0,
    )


def change_brightness(image, beta=-40):
    result = image.astype(np.float32) + beta
    return np.clip(result, 0, 255).astype(np.uint8)


# 4. 테스트 이미지 5장 선택
# 다음 실행에서도 같은 이미지를 사용합니다.
sample_indices = [0, 1, 2, 3, 4]

column_titles = [
    "Original",
    "Noise: sigma=25",
    "Blur: kernel=5",
    "Brightness: -40",
]

fig, axes = plt.subplots(
    len(sample_indices),
    4,
    figsize=(12, 12),
)

for row, index in enumerate(sample_indices):
    pil_image, label = dataset[index]

    # CIFAR-10 이미지를 RGB 픽셀 배열로 변환
    original = np.array(pil_image)

    versions = [
        original,
        add_noise(original, seed=42 + index),
        apply_blur(original),
        change_brightness(original),
    ]

    class_name = dataset.classes[label]

    for col, image in enumerate(versions):
        ax = axes[row, col]

        # 픽셀을 그대로 확대해 보여줍니다.
        ax.imshow(image, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

        if row == 0:
            ax.set_title(column_titles[col])

        if col == 0:
            ax.set_ylabel(
                f"Index {index}\n{class_name}",
                fontsize=11,
            )

    print(
        f"이미지 번호: {index}, "
        f"정답: {class_name}, "
        f"크기: {original.shape}"
    )


# 5. 비교 이미지 저장
fig.tight_layout()

output_path = result_dir / "cifar10_preprocessing.png"

fig.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight",
)

plt.show()

print("CIFAR-10 전처리 완료!")
print("결과 저장 위치:", output_path)