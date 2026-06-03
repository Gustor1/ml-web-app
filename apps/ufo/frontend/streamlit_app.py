import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


st.set_page_config(page_title="UFO Project", page_icon="🛸", layout="wide")


def get_backend_url() -> str:
    return os.getenv("UFO_API_URL", "http://localhost:8001").rstrip("/")


def fetch_json(url: str, params: dict[str, object] | None = None) -> dict[str, object]:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


st.title("UFO Project")
st.caption("Explorez un jeu de données de signalements et testez une migration FastAPI moderne.")

backend_url = st.sidebar.text_input("Backend URL", value=get_backend_url())
state_filter = st.sidebar.text_input("State filter", value="")
shape_filter = st.sidebar.text_input("Shape filter", value="")
year_filter = st.sidebar.text_input("Year filter", value="")
limit_filter = st.sidebar.slider("Limit", min_value=5, max_value=50, value=20, step=5)

stats = None
records = pd.DataFrame()

try:
    stats = fetch_json(f"{backend_url}/stats")
    query_params: dict[str, object] = {"limit": limit_filter}
    if state_filter.strip():
        query_params["state"] = state_filter.strip()
    if shape_filter.strip():
        query_params["shape"] = shape_filter.strip()
    if year_filter.strip():
        query_params["year"] = int(year_filter.strip())

    sightings_response = fetch_json(f"{backend_url}/sightings", params=query_params)
    records = pd.DataFrame(sightings_response["items"])
except Exception as exc:
    st.error(f"Impossible de contacter l'API UFO: {exc}")

if stats:
    metric_left, metric_middle, metric_right = st.columns(3)
    metric_left.metric("Total sightings", stats["total"])
    metric_middle.metric("States tracked", len(stats["top_states"]))
    metric_right.metric("Shapes tracked", len(stats["shape_counts"]))

if not records.empty:
    chart_left, chart_right = st.columns([1, 1])

    with chart_left:
        st.subheader("Sightings table")
        st.dataframe(records, use_container_width=True, hide_index=True)

    with chart_right:
        st.subheader("Shape distribution")
        shape_frame = pd.DataFrame(
            {"shape": list(stats["shape_counts"].keys()), "count": list(stats["shape_counts"].values())}
        )
        fig = px.bar(shape_frame, x="shape", y="count", text="count", color="shape")
        fig.update_layout(showlegend=False, xaxis_title="Shape", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("JSON preview")
    st.json(records.head(3).to_dict(orient="records"))
