
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import numpy as np
import tf_keras as keras
from PIL import Image, ImageOps

st.set_page_config(
    page_title="EcoSort",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ EcoSort")
st.subheader("AI-Powered Waste Classification System")
st.write("Upload a waste image to identify its category.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, "keras_model.h5")
    labels_path = os.path.join(BASE_DIR, "labels.txt")

    model = keras.models.load_model(model_path, compile=False)

    with open(labels_path, "r") as file:
        labels = [line.strip() for line in file.readlines()]

    return model, labels

try:
    model, labels = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

disposal_tips = {
    "plastic": "♻️ Separate clean plastic for recycling.",
    "paper": "📄 Keep paper dry and send it for recycling.",
    "metal": "🥫 Separate metal cans for recycling.",
    "organic": "🌱 Put food scraps in a compost or wet-waste bin."
}

uploaded_file = st.file_uploader(
    "Upload waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Waste Image", use_container_width=True)

    if st.button("Identify Waste"):
        image = ImageOps.fit(
            image,
            (224, 224),
            Image.Resampling.LANCZOS
        )

        image_array = np.asarray(image).astype(np.float32)
        image_array = (image_array / 127.5) - 1
        data = np.expand_dims(image_array, axis=0)

        prediction = model.predict(data, verbose=0)
        index = int(np.argmax(prediction[0]))

        label = labels[index]
        confidence = float(prediction[0][index]) * 100

        if " " in label and label.split(" ", 1)[0].isdigit():
            label = label.split(" ", 1)[1]

        st.success(f"Category: {label}")
        st.write(f"Confidence: {confidence:.2f}%")

        tip = disposal_tips.get(label.strip().lower())

        if tip:
            st.info(f"Disposal suggestion: {tip}")
        else:
            st.info("Follow your local waste-management guidelines.")
