import torch
import timm

from timm.data import resolve_model_data_config


MODEL_NAMES = {
    "ViT": "vit_tiny_patch16_224",
    "DeiT": "deit_tiny_patch16_224",
    "Swin": "swin_tiny_patch4_window7_224",
    "MobileViT": "mobilevit_s"
}


def load_model(model_name, num_classes=2, pretrained=True):

    if model_name not in MODEL_NAMES:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    model = timm.create_model(
        MODEL_NAMES[model_name],
        pretrained=pretrained,
        num_classes=num_classes
    )

    return model


def get_model_config(model):

    config = resolve_model_data_config(model)

    return config


def count_parameters(model):

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable