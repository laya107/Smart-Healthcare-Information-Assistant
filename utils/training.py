import torch
import torch.nn as nn
import time
from pathlib import Path
from tqdm.auto import tqdm


def train_one_epoch(
    model, loader, criterion,
    optimizer, device, scaler
):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training"):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=device.type == "cuda"
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def validate(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in tqdm(
            loader, desc="Validation"
        ):

            images = images.to(device)
            labels = labels.to(device)

            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda"
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return running_loss / total, correct / total


def train_model(
    model,
    model_name,
    train_loader,
    val_loader,
    device,
    epochs=5,
    learning_rate=0.0001,
    save_dir="results"
):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda"
    )

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_accuracy = -1.0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    start_time = time.time()

    for epoch in range(epochs):

        print(f"\n{model_name} - Epoch {epoch + 1}/{epochs}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion,
            optimizer, device, scaler
        )

        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_acc * 100:.2f}%")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc * 100:.2f}%")

        if val_acc > best_accuracy:

            best_accuracy = val_acc

            base_model = (
                model.module
                if isinstance(model, nn.DataParallel)
                else model
            )

            torch.save(
                base_model.state_dict(),
                save_dir / f"{model_name}_best.pth"
            )

            print("Best model saved successfully!")

    elapsed = (time.time() - start_time) / 60

    print(f"\nTraining completed in {elapsed:.2f} minutes")
    print(f"Best validation accuracy: {best_accuracy * 100:.2f}%")

    return history