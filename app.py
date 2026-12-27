from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Vegetable Image Classification",
    page_icon="🥦",
    layout="wide",
)

# Order must match the class order the model was trained on.
CLASS_NAMES = [
    "Bean",
    "Bitter_Gourd",
    "Bottle_Gourd",
    "Brinjal",
    "Broccoli",
    "Cabbage",
    "Capsicum",
    "Carrot",
    "Cauliflower",
    "Cucumber",
    "Papaya",
    "Potato",
    "Pumpkin",
    "Radish",
    "Tomato",
]

MODEL_PATH = Path(__file__).resolve().parent / "weights" / "vegetable_cnn_base.keras"


@st.cache_resource
def load_model(path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(path)


def get_input_size(model: tf.keras.Model) -> tuple[int, int]:
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    height = shape[1] or 224
    width = shape[2] or 224
    return int(width), int(height)


def preprocess_image(image: Image.Image, target_size: tuple[int, int]) -> np.ndarray:
    resized = image.convert("RGB").resize(target_size)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


st.title("🥦 Vegetable Image Classification")
st.markdown(
    "Upload a vegetable image to classify it with a Keras CNN. "
    "The app shows the top prediction, its confidence, and the full probability breakdown."
)

if not MODEL_PATH.exists():
    st.error(
        f"Model not found at {MODEL_PATH}. "
        "Run the notebook to train and save it first."
    )
    st.stop()

model = load_model(str(MODEL_PATH))
target_width, target_height = get_input_size(model)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Choose an image to get a prediction.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
batch = preprocess_image(image, (target_width, target_height))

raw = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float64)
probs = raw if np.isclose(raw.sum(), 1.0, atol=1e-2) else tf.nn.softmax(raw).numpy()

labels = (
    CLASS_NAMES
    if len(CLASS_NAMES) == len(probs)
    else [f"Class_{i}" for i in range(len(probs))]
)

top_idx = int(np.argmax(probs))
top_label = labels[top_idx]
top_conf = float(probs[top_idx])

table = (
    pd.DataFrame({"label": labels, "probability": np.round(probs, 4)})
    .sort_values("probability", ascending=False)
    .reset_index(drop=True)
)

col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("Uploaded image")
    st.image(image, use_container_width=True)

with col2:
    st.subheader("Prediction")
    st.metric("Predicted vegetable", top_label, f"{top_conf * 100:.2f}% confidence")
    st.dataframe(table, use_container_width=True, hide_index=True)

st.subheader("Top 5 probabilities")
st.bar_chart(table.head(5).set_index("label"))

buf = BytesIO()
image.save(buf, format="PNG")
st.download_button(
    "Download image (PNG)",
    data=buf.getvalue(),
    file_name="vegetable.png",
    mime="image/png",
)
