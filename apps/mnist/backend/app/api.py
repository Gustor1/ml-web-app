from io import BytesIO

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .inference import predict_digit
from .model import load_or_train_model
from .schemas import HealthResponse, PredictionResponse
from .settings import get_settings

router = APIRouter(tags=["mnist"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    bundle = load_or_train_model(settings.model_path)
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

    settings = get_settings()
    bundle = load_or_train_model(settings.model_path)
    predicted_digit, confidence, probabilities = predict_digit(bundle, decoded)

    return PredictionResponse(
        predicted_digit=predicted_digit,
        confidence=confidence,
        probabilities=probabilities,
        model_name=bundle.model_name,
        accuracy=bundle.accuracy,
    )
