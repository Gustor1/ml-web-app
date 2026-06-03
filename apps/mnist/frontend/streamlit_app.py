from io import BytesIO
import os

import pandas as pd
import requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas


st.set_page_config(page_title="MNIST Digit Predictor", page_icon="✍️", layout="wide")


def get_backend_url() -> str:
    return os.getenv("MNIST_API_URL", "http://localhost:8000").rstrip("/")


def image_from_canvas(canvas_image) -> BytesIO:
    rgba_image = Image.fromarray(canvas_image.astype("uint8"), mode="RGBA")
    rgb_image = rgba_image.convert("RGB")
    buffer = BytesIO()
    rgb_image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


st.title("MNIST Digit Predictor")
st.caption("Dessinez un chiffre, envoyez l'image à l'API FastAPI et affichez la prédiction.")

backend_url = st.sidebar.text_input("Backend URL", value=get_backend_url())
st.sidebar.markdown("### Conseils")
st.sidebar.write("Utilisez un trait épais et un fond sombre pour rapprocher l'image du jeu de données d'entraînement.")

canvas_result = st_canvas(
    fill_color="#FFFFFF",
    stroke_width=24,
    stroke_color="#FFFFFF",
    background_color="#000000",
    drawing_mode="freedraw",
    height=280,
    width=280,
    key="mnist_canvas",
)

col_left, col_right = st.columns([1, 1])

with col_left:
    predict_clicked = st.button("Predict", type="primary")

with col_right:
    st.info("Le backend effectue un pré-traitement 8x8 avant la prédiction pour matcher le modèle baseline.")

if predict_clicked:
    if canvas_result.image_data is None:
        st.warning("Dessinez d'abord un chiffre.")
    else:
        try:
            payload = {"file": ("canvas.png", image_from_canvas(canvas_result.image_data), "image/png")}
            response = requests.post(f"{backend_url}/predict", files=payload, timeout=30)
            response.raise_for_status()
            prediction = response.json()
        except requests.RequestException as exc:
            st.error(f"Erreur de communication avec le backend: {exc}")
        else:
            st.success(f"Chiffre prédit: {prediction['predicted_digit']} avec confiance {prediction['confidence']:.2%}")
            st.write(f"Modèle: {prediction['model_name']} | Accuracy validation: {prediction['accuracy']:.2%}")

            probabilities = pd.DataFrame(
                {"digit": list(range(10)), "probability": prediction["probabilities"]}
            )
            st.bar_chart(probabilities.set_index("digit"))

            st.image(canvas_result.image_data, caption="Canvas capturé", use_container_width=True)
