from functools import lru_cache

import pandas as pd


_SAMPLE_DATA = [
    {"date": "2010-07-04", "city": "Phoenix", "state": "AZ", "country": "us", "shape": "light", "duration_minutes": 5.0, "description": "Three lights moved silently over the city."},
    {"date": "2011-10-12", "city": "Roswell", "state": "NM", "country": "us", "shape": "disk", "duration_minutes": 2.5, "description": "Silver disk hovering above the road."},
    {"date": "2012-03-18", "city": "Austin", "state": "TX", "country": "us", "shape": "triangle", "duration_minutes": 7.0, "description": "Triangular craft with bright corners."},
    {"date": "2012-08-22", "city": "Seattle", "state": "WA", "country": "us", "shape": "circle", "duration_minutes": 3.0, "description": "Circular object disappearing into clouds."},
    {"date": "2013-01-09", "city": "Miami", "state": "FL", "country": "us", "shape": "light", "duration_minutes": 1.5, "description": "Fast moving lights over the bay."},
    {"date": "2013-09-30", "city": "Denver", "state": "CO", "country": "us", "shape": "fireball", "duration_minutes": 4.0, "description": "Bright fireball splitting in two."},
    {"date": "2014-02-14", "city": "Chicago", "state": "IL", "country": "us", "shape": "disk", "duration_minutes": 6.0, "description": "Disk-like object silently rotating."},
    {"date": "2014-11-03", "city": "Las Vegas", "state": "NV", "country": "us", "shape": "triangle", "duration_minutes": 8.5, "description": "Three points of light in a triangle formation."},
    {"date": "2015-05-27", "city": "Portland", "state": "OR", "country": "us", "shape": "oval", "duration_minutes": 2.0, "description": "Oval object seen at dusk."},
    {"date": "2015-12-21", "city": "Nashville", "state": "TN", "country": "us", "shape": "light", "duration_minutes": 9.0, "description": "Cluster of lights changing color."},
    {"date": "2016-04-08", "city": "Boston", "state": "MA", "country": "us", "shape": "sphere", "duration_minutes": 4.5, "description": "Metallic sphere above the harbor."},
    {"date": "2016-10-19", "city": "San Diego", "state": "CA", "country": "us", "shape": "rectangle", "duration_minutes": 3.5, "description": "Rectangular craft with steady lights."},
    {"date": "2017-06-11", "city": "Albuquerque", "state": "NM", "country": "us", "shape": "disk", "duration_minutes": 5.0, "description": "Disk gliding above the desert."},
    {"date": "2017-09-04", "city": "Dallas", "state": "TX", "country": "us", "shape": "light", "duration_minutes": 1.0, "description": "Single light accelerating rapidly."},
    {"date": "2018-01-28", "city": "Tucson", "state": "AZ", "country": "us", "shape": "sphere", "duration_minutes": 12.0, "description": "Sphere with pulsating glow."},
    {"date": "2018-07-15", "city": "Orlando", "state": "FL", "country": "us", "shape": "triangle", "duration_minutes": 6.5, "description": "Low flying triangle with red lights."},
    {"date": "2019-02-20", "city": "Sacramento", "state": "CA", "country": "us", "shape": "oval", "duration_minutes": 2.2, "description": "Oval object leaving a faint trail."},
    {"date": "2019-09-29", "city": "Houston", "state": "TX", "country": "us", "shape": "circle", "duration_minutes": 4.2, "description": "Bright circle hovering motionless."},
    {"date": "2020-03-14", "city": "Reno", "state": "NV", "country": "us", "shape": "fireball", "duration_minutes": 2.8, "description": "Fireball crossing the night sky."},
    {"date": "2020-12-01", "city": "Atlanta", "state": "GA", "country": "us", "shape": "sphere", "duration_minutes": 3.8, "description": "Silent sphere above the highway."},
]


@lru_cache(maxsize=1)
def load_sightings_frame() -> pd.DataFrame:
    frame = pd.DataFrame(_SAMPLE_DATA)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["year"] = frame["date"].dt.year
    return frame


def filter_sightings(state: str | None = None, shape: str | None = None, year: int | None = None, limit: int = 50) -> pd.DataFrame:
    frame = load_sightings_frame().copy()

    if state:
        frame = frame[frame["state"].str.lower() == state.lower()]
    if shape:
        frame = frame[frame["shape"].str.lower() == shape.lower()]
    if year is not None:
        frame = frame[frame["year"] == year]

    frame = frame.sort_values("date", ascending=False).head(limit).copy()
    frame["date"] = frame["date"].dt.date
    return frame


def build_stats(frame: pd.DataFrame) -> dict[str, object]:
    shape_counts = frame["shape"].value_counts().sort_values(ascending=False)
    year_counts = frame.groupby("year").size().sort_index()
    top_states = frame["state"].value_counts().head(5).index.tolist()

    return {
        "total": int(len(frame)),
        "shape_counts": {str(key): int(value) for key, value in shape_counts.items()},
        "year_counts": {str(key): int(value) for key, value in year_counts.items()},
        "top_states": top_states,
    }
