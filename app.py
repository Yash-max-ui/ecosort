import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import tensorflow as tf
import tf_keras as keras
import numpy as np
from PIL import Image, ImageOps


# Page setup
st.set_page_config(page_title="EcoSort", page_icon="♻️")
st.title("♻️ EcoSort – AI-Powered Waste Classification")
st.write("Upload a photo of a waste item to identify its category and get proper disposal instructions.")

# 1. Function to load the model and labels using Legacy Keras (tf_keras)
@st.cache_resource
def load_waste_model():
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "waste_model.keras"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found. Files available: {os.listdir(os.path.dirname(os.path.abspath(__file__)))}"
        )

    model = keras.models.load_model(model_path, compile=False)

    with open("labels.txt", "r") as f:
        class_names = [line.strip() for line in f.readlines()]

    return model, class_names


# Load the model
try:
    model, class_names = load_waste_model()

except Exception as e:
    st.error(f"Error loading model or labels.txt: {e}")
    st.stop()
 

# 2. Disposal suggestions for each waste category
disposal_tips = {
    "plastic": "🔵 **Blue Dustbin (Dry Waste):** Rinse and dry plastic items before placing them in the Blue recycling bin.",
    "paper": "🔵 **Blue Dustbin (Dry Waste):** Keep paper and cardboard clean and dry, then dispose of them in the Blue recycling bin.",
    "metal": "🔵 **Blue Dustbin (Dry Waste):** Empty and rinse metal cans or containers before placing them in the Blue recycling bin.",
    "glass": "🔵 **Blue Dustbin (Dry Waste):** Safely wrap broken glass or place clean glass bottles in the Blue recycling bin.",
    "organic": "🟢 **Green Dustbin (Wet Waste):** Dispose of food scraps, fruit peels, and garden waste in the Green bin for composting.",
    "biodegradable": "🟢 **Green Dustbin (Wet Waste):** Place biodegradable waste in the Green bin so it can be converted into compost.",
    "e-waste": "🔴 **E-Waste Collection Center:** Do not throw electronics or batteries in regular bins. Drop them off at an authorized e-waste collection center."
}

# 3. Streamlit image upload widget
uploaded_file = st.file_uploader("Choose an image (JPG, JPEG, PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    st.write("🔍 **Analyzing waste item...**")

    # 4. Preprocess the image to match Teachable Machine format (224x224)
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    size = (224, 224)
    image_resized = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    image_array = np.asarray(image_resized)
    
    # Normalize image pixel values between -1 and 1
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data[0] = normalized_image_array

    # 5. Run model prediction
    prediction = model.predict(data)
    index = np.argmax(prediction)
    raw_label = class_names[index]
    confidence_score = prediction[0][index] * 100

    # Remove leading index number from Teachable Machine labels (e.g., "0 Plastic" -> "Plastic")
    clean_label = raw_label.split(" ", 1)[1] if " " in raw_label and raw_label[0].isdigit() else raw_label

    # 6. Display result and disposal suggestion
    st.subheader(f"📌 Category: **{clean_label}**")
    st.write(f"**Confidence:** {confidence_score:.2f}%")

    # Match the predicted label with a disposal tip
    matched_tip = None
    for key, tip in disposal_tips.items():
        if key in clean_label.lower():
            matched_tip = tip
            break

    if matched_tip:
        st.success(f"💡 **Disposal Suggestion:**\n\n{matched_tip}")
    else:
        st.info("💡 **Disposal Suggestion:** Follow your local municipal guidelines and separate dry waste (Blue bin) from wet waste (Green bin).")
