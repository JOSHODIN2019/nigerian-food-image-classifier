import os
import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(page_title="Food Image Classifier", layout="centered")

# Inject Montserrat font and a few light, clean styling tweaks
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Montserrat', sans-serif;
    }

    .result-card {
        background-color: #F4F8F4;
        border: 1px solid #DDE5DD;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 1rem;
    }
    .result-label {
        font-size: 0.95rem;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }
    .result-value {
        font-size: 2rem;
        font-weight: 600;
        color: #2E7D32;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Friendly display names for each food category
DISPLAY_NAMES = {
    "afang_soup": "Afang Soup",
    "egusi": "Egusi Soup",
    "moi_moi": "Moi Moi",
    "pasta": "Pasta",
    "pizza": "Pizza",
    "rice_and_stew": "Rice and Stew",
    "sandwich": "Sandwich",
    "waffles": "Waffles",
}


# ------------------------------------------------------------------
# Cached loaders for the model and its metadata
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(os.path.join(BASE_DIR, "food_cnn_model.keras"))


@st.cache_data
def load_class_names():
    with open(os.path.join(BASE_DIR, "class_names.json")) as f:
        return json.load(f)


@st.cache_data
def load_model_info():
    with open(os.path.join(BASE_DIR, "model_info.json")) as f:
        return json.load(f)


model = load_model()
class_names = load_class_names()
info = load_model_info()
img_size = tuple(info["parameters"]["image_size"])


# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("Food Image Classifier")
st.write(
    "Upload a photo of a dish and the model will identify which food it is. "
    "The classifier recognises both Nigerian and foreign dishes."
)

uploaded_file = st.file_uploader("Upload a food image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("Sorry, that file couldn't be read as an image. Please try a JPG or PNG photo.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Your Image", width="stretch")

        with st.spinner("Identifying the dish..."):
            processed = image.resize(img_size)
            array = np.array(processed, dtype="float32") / 255.0
            array = np.expand_dims(array, axis=0)

            prediction = model.predict(array, verbose=0)
            predicted_index = int(np.argmax(prediction, axis=1)[0])
            predicted_label = class_names[predicted_index]
            predicted_name = DISPLAY_NAMES.get(
                predicted_label, predicted_label.replace("_", " ").title()
            )

        with col2:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Predicted Food</div>
                    <div class="result-value">{predicted_name}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    st.info("Upload an image above to get started.")


# ------------------------------------------------------------------
# About this model
# ------------------------------------------------------------------
with st.expander("About this model"):
    st.markdown(f"**Model:** {info['model_name']}")

    st.markdown("**Architecture:**")
    st.write(info["parameters"]["architecture"])

    st.markdown("**Dataset:**")
    st.write(info["dataset"]["description"])
    st.write(
        "Food categories: "
        + ", ".join(DISPLAY_NAMES.get(c, c) for c in info["dataset"]["classes"])
    )
    st.write(
        f"Total images: {info['dataset']['total_images']} "
        f"(Training: {info['dataset']['train_images']}, "
        f"Testing: {info['dataset']['test_images']})"
    )

    st.markdown("**Training parameters:**")
    st.write(f"- Image size: {img_size[0]} x {img_size[1]} pixels")
    st.write(f"- Epochs: {info['parameters']['epochs']}")
    st.write(f"- Batch size: {info['parameters']['batch_size']}")
    st.write(f"- Optimizer: {info['parameters']['optimizer']}")
    st.write(f"- Loss function: {info['parameters']['loss']}")
    st.write(f"- Data augmentation: {info['parameters']['augmentation']}")
    st.write(f"- Train/test split: {info['parameters']['train_test_split']}")
