import torch
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)


def evaluate_model(model, test_loader, device):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs, dim=1
            )

            predictions = torch.argmax(
                outputs, dim=1
            )

            all_labels.extend(labels.cpu().numpy())

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)
    y_prob = np.array(all_probabilities)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "roc_auc": roc_auc_score(y_true, y_prob)
    }

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    fpr, tpr, thresholds = roc_curve(
        y_true, y_prob
    )

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob
    }