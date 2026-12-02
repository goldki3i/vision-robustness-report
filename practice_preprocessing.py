from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt


# 1. 연습용 이미지 만들기
# 이미지 크기: 세로 256, 가로 256, RGB 색상 3개
image = np.full((256, 256, 3), 200, dtype=np.uint8)

# 색상은 RGB 순서로 지정
cv2.rectangle(image, (30, 40), (120, 130), (255, 60, 60), -1)
cv2.circle(image, (180, 170), 45, (50, 100, 255), -1)
cv2.putText(
    image,
    "VISION",
    (35, 225),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 0, 0),
    2,
)


# 2. 가우시안 노이즈 추가
# seed를 고정해서 다시 실행해도 같은 잡음이 나오도록 설정
rng = np.random.default_rng(seed=42)
noise = rng.normal(loc=0, scale=25, size=image.shape)

noisy_image = np.clip(
    image.astype(np.float32) + noise,
    0,
    255,
).astype(np.uint8)


# 3. 블러 적용
# 주변 픽셀을 섞어 이미지가 흐릿해지도록 처리
blurred_image = cv2.GaussianBlur(image, (15, 15), 0)


# 4. 밝기 감소
# 모든 픽셀값에서 60을 빼서 어둡게 처리
dark_image = np.clip(
    image.astype(np.float32) - 60,
    0,
    255,
).astype(np.uint8)


# 5. 네 이미지를 한 화면에 표시
images = [image, noisy_image, blurred_image, dark_image]
titles = ["Original", "Gaussian Noise", "Blur", "Brightness -60"]

fig, axes = plt.subplots(1, 4, figsize=(12, 3))

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")

fig.tight_layout()


# 6. 코드 파일이 있는 폴더 아래 results 폴더에 그림 저장
project_dir = Path(__file__).resolve().parent
output_dir = project_dir / "results"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "preprocessing_demo.png"
fig.savefig(output_path, dpi=150, bbox_inches="tight")

plt.show()

print("이미지 전처리 실행 완료!")
print("결과 저장 위치:", output_path)