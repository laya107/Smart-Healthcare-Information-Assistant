import torch
import numpy as np

from pathlib import Path
from PIL import Image
from torchvision import transforms

from models.model_loader import (
    load_model,
    get_model_config
)

from utils.preprocessing import preprocess_image


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

DEVICE = torch.device("cpu")

CLASS_NAMES = {
    0: "Non-Pneumonia",
    1: "Pneumonia"
}

MODEL_FILES = {
    "ViT": "ViT_best.pth",
    "DeiT": "DeiT_best.pth",
    "Swin": "Swin_best.pth",
    "MobileViT": "MobileViT_best.pth"
}


def load_trained_model(model_name):

    if model_name not in MODEL_FILES:
        raise ValueError("Invalid model name")

    model_path = RESULTS_DIR / MODEL_FILES[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {model_path}"
        )

    model = load_model(
        model_name,
        num_classes=2,
        pretrained=False
    )

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)
    model.eval()

    return model


def prepare_image(file_path, model):

    file_path = Path(file_path)

    if file_path.suffix.lower() == ".dcm":

        image_array = preprocess_image(file_path)

        image = Image.fromarray(image_array)

    elif file_path.suffix.lower() in [
        ".png", ".jpg", ".jpeg"
    ]:

        with Image.open(file_path) as uploaded_image:
            image = uploaded_image.convert("RGB")

    else:

        raise ValueError("Unsupported image format")

    config = get_model_config(model)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config["mean"],
            std=config["std"]
        )
    ])

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(DEVICE)


def predict_image(file_path, model):

    image_tensor = prepare_image(
        file_path,
        model
    )

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        ).item()

    return {
        "prediction": CLASS_NAMES[predicted_class],

        "confidence": float(
            probabilities[0][predicted_class]
        ) * 100,

        "non_pneumonia_probability": float(
            probabilities[0][0]
        ) * 100,

        "pneumonia_probability": float(
            probabilities[0][1]
        ) * 100
    }


if __name__ == "__main__":

    print("Prediction module verification")
    print("-" * 40)

    print("Device:", DEVICE)

    for model_name, filename in MODEL_FILES.items():

        model_path = RESULTS_DIR / filename

        print(
            model_name,
            "- Weights available:",
            model_path.exists()
        )

    print("\nPrediction module imported successfully!")

    print("For educational research only.")