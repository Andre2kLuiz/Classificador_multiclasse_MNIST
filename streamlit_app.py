import streamlit as st
import numpy as np
from streamlit_drawable_canvas import st_canvas
import joblib
from PIL import Image, ImageOps

@st.cache_resource
def load_model():
    return joblib.load("modelos/modelo_xgboost_mnist.pkl")

model = load_model()

st.title("Reconhecimento MNIST - Desenhe um Dígito")

canvas_result = st_canvas(
    fill_color="black",
    stroke_color="white",
    stroke_width=15,
    background_color="black",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas_result.image_data is not None:

    img = Image.fromarray(canvas_result.image_data.astype("uint8")).convert("L")
    img = ImageOps.invert(img)
    img = img.resize((28, 28))

    img_array = np.array(img).astype("float32") / 255.0

    import cv2
    img_array = cv2.GaussianBlur(img_array, (3, 3), 0)

    # --- NOVO: DETECTAR CANVAS VAZIO ---
    if np.sum(img_array) < 10:
        st.warning("Nenhum dígito foi desenhado!")
        st.stop()

    img_array = img_array.reshape(1, -1)

    pred = model.predict(img_array)[0]
    st.markdown(f"# 🔢 Número previsto: **{pred}**")

