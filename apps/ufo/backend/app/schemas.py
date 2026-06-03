from datetime import date

from pydantic import BaseModel, Field


class UfoSighting(BaseModel):
    date: date
    city: str
    state: str
    country: str = Field(default="us")
    shape: str
    duration_minutes: float
    description: str
    year: int


class UfoSightingsResponse(BaseModel):
    total: int
    items: list[UfoSighting]


class UfoStatsResponse(BaseModel):
    total: int
    shape_counts: dict[str, int]
    year_counts: dict[str, int]
    top_states: list[str]
