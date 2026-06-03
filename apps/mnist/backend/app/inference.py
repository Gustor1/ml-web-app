import numpy as np
from PIL import Image

from .model import ModelBundle, predict_proba


def image_to_features(image: Image.Image) -> np.ndarray:
    grayscale = image.convert("L")
    resized = grayscale.resize((8, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return (pixels.reshape(1, -1) * 16.0).astype(np.float32)


def predict_digit(bundle: ModelBundle, image: Image.Image) -> tuple[int, float, list[float]]:
    features = image_to_features(image)
    probabilities = predict_proba(bundle, features)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])
    return predicted_digit, confidence, probabilities.astype(float).tolist()
