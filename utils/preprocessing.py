import cv2
import numpy as np
import pydicom

from pydicom.pixels import apply_modality_lut
from pathlib import Path


IMAGE_SIZE = 224


def preprocess_image(file_path, image_size=IMAGE_SIZE):

    # Read DICOM image
    dicom = pydicom.dcmread(file_path)

    # Extract pixel data
    image = apply_modality_lut(
        dicom.pixel_array, dicom
    ).astype(np.float32)

    # Normalize pixel values between 0 and 255
    min_value = image.min()
    max_value = image.max()

    if max_value > min_value:
        image = (
            (image - min_value)
            / (max_value - min_value)
        ) * 255
    else:
        image = np.zeros_like(image)

    # Handle inverted grayscale images
    if dicom.PhotometricInterpretation == "MONOCHROME1":
        image = 255 - image

    image = image.astype(np.uint8)

    # Resize image
    image = cv2.resize(
        image,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA
    )

    # Convert grayscale to RGB
    image = cv2.cvtColor(
        image, cv2.COLOR_GRAY2RGB
    )

    return image


def save_processed_image(input_path, output_path):

    image = preprocess_image(input_path)

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )

    if not success:
        raise IOError(
            f"Failed to save image: {output_path}"
        )

    return output_path