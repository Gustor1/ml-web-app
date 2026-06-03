from fastapi import APIRouter

from .schemas import UfoSightingsResponse, UfoStatsResponse
from .service import build_stats, filter_sightings, load_sightings_frame

router = APIRouter(tags=["ufo"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/sightings", response_model=UfoSightingsResponse)
def list_sightings(state: str | None = None, shape: str | None = None, year: int | None = None, limit: int = 50) -> UfoSightingsResponse:
    frame = filter_sightings(state=state, shape=shape, year=year, limit=limit)
    return UfoSightingsResponse(total=int(len(frame)), items=frame.to_dict(orient="records"))


@router.get("/stats", response_model=UfoStatsResponse)
def stats() -> UfoStatsResponse:
    frame = load_sightings_frame()
    data = build_stats(frame)
    return UfoStatsResponse(**data)
