import json
from pathlib import Path

import torch

from models.model_loader import load_model, get_model_config
from utils.data_loader import create_data_loaders
from utils.training import train_model


def train_mobilevit(
    train_df,
    val_df,
    test_df,
    image_dir,
    epochs=5,
    batch_size=16,
    learning_rate=0.0001,
    save_dir="results"
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = load_model(
        "MobileViT",
        num_classes=2,
        pretrained=True
    )

    config = get_model_config(model)

    train_loader, val_loader, test_loader = create_data_loaders(
        train_df,
        val_df,
        test_df,
        image_dir,
        batch_size=batch_size,
        num_workers=0,
        mean=config["mean"],
        std=config["std"]
    )

    model = model.to(device)

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    history = train_model(
        model=model,
        model_name="MobileViT",
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        learning_rate=learning_rate,
        save_dir=save_dir
    )

    history_path = Path(save_dir) / "MobileViT_history.json"

    with open(history_path, "w") as f:
        json.dump(history, f, indent=4)

    return history