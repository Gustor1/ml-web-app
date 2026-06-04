import numpy as np
from PIL import Image, ImageOps

from .model import ModelBundle, predict_proba


def image_to_features(image: Image.Image) -> np.ndarray:
    # Convertir en niveaux de gris
    grayscale = image.convert("L")
    
    # S'assurer que le fond est noir et le chiffre blanc
    # (load_digits: fond noir=0, chiffre=valeurs hautes)
    arr = np.asarray(grayscale, dtype=np.float32)
    
    # Si l'image est majoritairement claire (fond blanc), inverser
    if arr.mean() > 127:
        grayscale = ImageOps.invert(grayscale)
    
    # Redimensionner en 8x8 avec NEAREST pour garder les contours nets
    resized = grayscale.resize((8, 8), Image.Resampling.NEAREST)
    
    # Normaliser vers [0, 16] comme load_digits
    pixels = np.asarray(resized, dtype=np.float32)
    pixels = (pixels / 255.0) * 16.0
    
    return pixels.reshape(1, -1).astype(np.float32)


def predict_digit(bundle: ModelBundle, image: Image.Image) -> tuple[int, float, list[float]]:
    features = image_to_features(image)
    probabilities = predict_proba(bundle, features)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])
    return predicted_digit, confidence, probabilities.astype(float).tolist()