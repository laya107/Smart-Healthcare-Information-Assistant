import torch
import gc

from utils.prediction import load_trained_model

model_names = [
    "ViT",
    "DeiT",
    "Swin",
    "MobileViT"
]

print("Testing all four trained models")
print("-" * 50)

for name in model_names:

    print(f"\nTesting {name}...")

    model = load_trained_model(name)

    dummy_image = torch.zeros(1, 3, 224, 224)

    with torch.inference_mode():

        output = model(dummy_image)

    print("Model loaded successfully")
    print("Output shape:", output.shape)
    print("Finite values:", torch.isfinite(output).all().item())

    del model, output, dummy_image

    gc.collect()

print("\nAll four model tests completed!")