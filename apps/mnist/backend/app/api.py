from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .inference import predict_digit
from .model import ModelBundle, load_or_train_model
from .schemas import HealthResponse, PredictionResponse
from .settings import get_settings

router = APIRouter(tags=["mnist"])

# Chargé une seule fois au démarrage
_bundle: ModelBundle | None = None


def get_bundle() -> ModelBundle:
    global _bundle
    if _bundle is None:
        settings = get_settings()
        _bundle = load_or_train_model(settings.model_path)
    return _bundle


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    bundle = get_bundle()
    return HealthResponse(
        model_name=bundle.model_name,
        accuracy=bundle.accuracy,
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty image payload")

    try:
        decoded = Image.open(BytesIO(raw_bytes))
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc

    bundle = get_bundle()
    predicted_digit, confidence, probabilities = predict_digit(bundle, decoded)

    return PredictionResponse(
        predicted_digit=predicted_digit,
        confidence=confidence,
        probabilities=probabilities,
        model_name=bundle.model_name,
        accuracy=bundle.accuracy,
    )