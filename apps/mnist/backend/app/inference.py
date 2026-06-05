cat > apps/mnist/backend/app/inference.py << 'EOF'
import numpy as np
from PIL import Image, ImageOps, ImageFilter

from .model import ModelBundle, predict_proba


def image_to_features(image: Image.Image) -> np.ndarray:
    grayscale = image.convert("L")

    arr = np.asarray(grayscale, dtype=np.float32)
    if arr.mean() > 127:
        grayscale = ImageOps.invert(grayscale)

    grayscale = grayscale.filter(ImageFilter.GaussianBlur(radius=1))

    bbox = grayscale.getbbox()
    if bbox:
        grayscale = grayscale.crop(bbox)

    margin = 4
    size = max(grayscale.size)
    padded = Image.new("L", (size + margin * 2, size + margin * 2), 0)
    padded.paste(grayscale, (margin, margin))
    resized = padded.resize((28, 28), Image.Resampling.LANCZOS)

    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return pixels.reshape(1, -1)


def predict_digit(bundle: ModelBundle, image: Image.Image) -> tuple[int, float, list[float]]:
    features = image_to_features(image)
    probabilities = predict_proba(bundle, features)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit])
    return predicted_digit, confidence, probabilities.astype(float).tolist()
EOF