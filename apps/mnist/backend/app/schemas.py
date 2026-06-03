from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(default="ok")
    model_name: str
    accuracy: float


class PredictionResponse(BaseModel):
    predicted_digit: int
    confidence: float
    probabilities: list[float]
    model_name: str
    accuracy: float
