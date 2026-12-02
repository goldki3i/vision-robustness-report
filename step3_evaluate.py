from pathlib import Path
import csv
import time

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.models import resnet50, ResNet50_Weights

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import normalize


# 1. 실험 설정
# 클래스마다 같은 수의 이미지를 사용합니다.
FIRST_EXPANSION_PER_CLASS = 100
TRAIN_PER_CLASS = 20     # 10개 클래스 × 20장 = 200장
TEST_PER_CLASS = 10      # 10개 클래스 × 10장 = 100장

BATCH_SIZE = 8
SEED = 42

project_dir = Path(__file__).resolve().parent

MODEL_WEIGHTS = {
    "ResNet50": "IMAGENET1K_V2",
    "CLIP": "openai/clip-vit-base-patch32",
    "DINOv2": "facebook/dinov2-small",
}


def load_encoder(model_name, device):
    weights_name = MODEL_WEIGHTS[model_name]
    if model_name == "ResNet50":
        weights = ResNet50_Weights[weights_name]
        preprocess = weights.transforms()
        model = resnet50(weights=weights)
        model.fc = nn.Identity()
        model = model.to(device).eval()

        def encode_batch(images):
            batch = torch.stack([preprocess(image) for image in images])
            return model(batch.to(device))

        return encode_batch

    from transformers import AutoImageProcessor, CLIPVisionModelWithProjection, Dinov2Model

    preprocess = AutoImageProcessor.from_pretrained(weights_name)
    if model_name == "CLIP":
        model = CLIPVisionModelWithProjection.from_pretrained(weights_name)
        output_key = "image_embeds"
    else:
        model = Dinov2Model.from_pretrained(weights_name)
        output_key = "pooler_output"
    model = model.to(device).eval()

    def encode_batch(images):
        inputs = preprocess(images=images, return_tensors="pt")
        outputs = model(pixel_values=inputs.pixel_values.to(device), return_dict=True)
        return outputs[output_key]

    return encode_batch


# 클래스마다 같은 수의 이미지를 무작위로 선택
def select_indices(dataset, per_class, seed):
    rng = np.random.default_rng(seed)
    targets = np.array(dataset.targets)
    selected = []

    for class_id in range(10):
        candidates = np.flatnonzero(targets == class_id)
        chosen = rng.choice(
            candidates,
            size=per_class,
            replace=False,
        )
        selected.extend(chosen.tolist())

    return np.array(selected, dtype=np.int64)


# 3. 이미지 손상 함수
def corrupt_image(image, condition, index):
    x = np.array(image)

    if condition == "noise":
        # 이미지 번호별로 고정된 잡음 생성
        rng = np.random.default_rng(SEED + int(index))
        noise = rng.normal(0, 25, x.shape)
        x = np.clip(
            x.astype(np.float32) + noise,
            0,
            255,
        ).astype(np.uint8)

    elif condition == "blur":
        x = cv2.GaussianBlur(x, (5, 5), 0)

    elif condition == "dark":
        x = np.clip(
            x.astype(np.float32) - 40,
            0,
            255,
        ).astype(np.uint8)

    elif condition != "clean":
        raise ValueError("알 수 없는 조건: " + condition)

    return Image.fromarray(x)


# 5. 이미지를 조금씩 나누어 특징 추출
def extract_features(dataset, indices, condition, description, encode_batch):
    feature_parts = []
    labels = []

    total_batches = (
        len(indices) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_number, start in enumerate(
        range(0, len(indices), BATCH_SIZE),
        start=1,
    ):
        batch_indices = indices[start:start + BATCH_SIZE]
        inputs = []

        for index in batch_indices:
            image, label = dataset[int(index)]
            image = corrupt_image(image, condition, index)

            inputs.append(image)
            labels.append(label)

        with torch.inference_mode():
            features = encode_batch(inputs)

        feature_parts.append(features.cpu().numpy())

        print(
            f"{description}: "
            f"{batch_number}/{total_batches} 묶음 완료",
            flush=True,
        )

    features = np.concatenate(feature_parts, axis=0)

    # 각 이미지의 특징 벡터 길이를 1로 맞춤
    features = normalize(features, norm="l2")

    return features, np.array(labels)



def select_training_indices(dataset, per_class):
    if per_class <= TRAIN_PER_CLASS:
        return select_indices(dataset, per_class, SEED)

    # 200장 및 1,000장 실험의 학습 표본을 포함합니다.
    if per_class > FIRST_EXPANSION_PER_CLASS:
        base_per_class = FIRST_EXPANSION_PER_CLASS
        base_indices = select_training_indices(dataset, base_per_class)
        sample_seed = SEED + 3
    else:
        base_per_class = TRAIN_PER_CLASS
        base_indices = select_indices(dataset, base_per_class, SEED)
        sample_seed = SEED + 2
    targets = np.asarray(dataset.targets)
    rng = np.random.default_rng(sample_seed)
    extra_indices = []
    for class_id in range(len(dataset.classes)):
        candidates = np.flatnonzero(targets == class_id)
        remaining = np.setdiff1d(candidates, base_indices, assume_unique=True)
        extra_indices.append(
            rng.choice(remaining, size=per_class - base_per_class, replace=False)
        )
    return np.concatenate([base_indices, *extra_indices])


def run_evaluation(
    model_name="ResNet50", result_dir=None, show_plot=True, *,
    train_per_class=TRAIN_PER_CLASS,
):
    weights_name = MODEL_WEIGHTS[model_name]
    if result_dir is None:
        folder = (
            "resnet_pilot" if model_name == "ResNet50" and train_per_class == TRAIN_PER_CLASS
            else f"{model_name.lower()}_train_{train_per_class * 10}"
        )
        result_dir = project_dir / "results" / folder
    result_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("사용 장치:", device, flush=True)
    start_time = time.time()


    # 2. 학습용과 테스트용 데이터를 따로 불러오기
    train_data = CIFAR10(
        root=str(project_dir / "data"),
        train=True,
        download=True,
    )

    test_data = CIFAR10(
        root=str(project_dir / "data"),
        train=False,
        download=True,
    )


    train_indices = select_training_indices(train_data, train_per_class)

    test_indices = select_indices(
        test_data, TEST_PER_CLASS, SEED + 1
    )

    # 다음 모델에서도 같은 표본을 사용할 수 있게 저장
    np.savez(
        result_dir / "sample_indices.npz",
        train_indices=train_indices,
        test_indices=test_indices,
    )

    print("학습 이미지:", len(train_indices), flush=True)
    print("테스트 이미지:", len(test_indices), flush=True)


    print(f"{model_name} 준비 중...", flush=True)
    encode_batch = load_encoder(model_name, device)

    # 6. 깨끗한 학습 이미지로 분류기 학습
    train_features, train_labels = extract_features(
        train_data,
        train_indices,
        "clean",
        "학습 특징 추출",
        encode_batch,
    )

    print("분류기 학습 중...", flush=True)

    classifier = LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=SEED,
    )

    classifier.fit(train_features, train_labels)

    print("분류기 학습 완료!", flush=True)


    # 7. 같은 분류기로 원본과 손상 이미지 평가
    conditions = ["clean", "noise", "blur", "dark"]

    results = []
    prediction_records = []
    clean_accuracy = None

    for condition in conditions:
        test_features, test_labels = extract_features(
            test_data,
            test_indices,
            condition,
            f"테스트 [{condition}]",
            encode_batch,
        )

        predictions = classifier.predict(test_features)
        accuracy = accuracy_score(test_labels, predictions)

        if condition == "clean":
            clean_accuracy = accuracy

        drop_pp = (clean_accuracy - accuracy) * 100

        results.append({
            "condition": condition,
            "accuracy_percent": accuracy * 100,
            "drop_pp": drop_pp,
            "test_count": len(test_labels),
        })

        for index, label, prediction in zip(
            test_indices, test_labels, predictions
        ):
            prediction_records.append({
                "condition": condition,
                "image_index": int(index),
                "true_class": test_data.classes[int(label)],
                "predicted_class": test_data.classes[int(prediction)],
                "correct": int(label == prediction),
            })

        print(
            f"[{condition}] 정확도: {accuracy * 100:.1f}%, "
            f"원본 대비 하락: {drop_pp:.1f}%p",
            flush=True,
        )


    # 8. 결과표와 개별 예측 저장
    csv_path = result_dir / "accuracy_results.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    with (result_dir / "predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(prediction_records[0].keys())
        )
        writer.writeheader()
        writer.writerows(prediction_records)


    # 9. 실행 설정 기록
    settings = (
        f"Experiment: {model_name} pilot\n"
        f"Weights: {weights_name}\n"
        f"Feature dimension: {train_features.shape[1]}\n"
        f"Train count: {len(train_indices)}\n"
        f"Test count: {len(test_indices)}\n"
        f"Seed: {SEED}\n"
        f"Additional training sample seeds: {SEED + 2}, {SEED + 3}\n"
        "Training images: clean only\n"
        "Feature normalization: L2\n"
        "Classifier: LogisticRegression, C=1.0\n"
        "Noise: sigma=25\n"
        "Blur: Gaussian kernel=5x5\n"
        "Brightness: beta=-40\n"
        f"torch: {torch.__version__}\n"
        f"Device: {device}\n"
    )

    (result_dir / "settings.txt").write_text(
        settings, encoding="utf-8"
    )


    # 10. 정확도 그래프 저장
    values = [row["accuracy_percent"] for row in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        conditions,
        values,
        color=["gray", "orange", "steelblue", "purple"],
    )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{model_name}: {len(train_indices)} train / {len(test_indices)} test")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.1f}%",
            ha="center",
        )

    fig.tight_layout()
    fig.savefig(
        result_dir / "accuracy_chart.png",
        dpi=150,
    )
    if show_plot:
        plt.show()
    plt.close(fig)


    print("\n===== 최종 결과 =====")
    for row in results:
        print(
            f"{row['condition']:>5}: "
            f"{row['accuracy_percent']:.1f}% "
            f"(하락 {row['drop_pp']:.1f}%p)"
        )

    print("결과 폴더:", result_dir)
    print(f"총 소요 시간: {(time.time() - start_time) / 60:.1f}분")
    return results


if __name__ == "__main__":
    run_evaluation()
