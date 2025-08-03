import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load the trained model once
@st.cache_resource
def load_model_once():
    return load_model("cats_vs_dogs_model.h5")

model = load_model_once()

# Title and Instructions
st.title("🐱🐶 Cat vs Dog Classifier")
st.markdown("Upload an image of a cat or dog, then click **Predict** to see the result.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

# Only proceed if a file is uploaded
if uploaded_file is not None:
    image_file = Image.open(uploaded_file).convert("RGB")

    # Display the image at smaller size
    st.image(image_file, caption="Uploaded Image", width=250)

    # Add a predict button
    if st.button("Predict"):
        # Preprocess the image
        img = image_file.resize((180, 180))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        prediction = model.predict(img_array)[0][0]
        label = "Dog 🐶" if prediction >= 0.5 else "Cat 🐱"
        confidence = prediction if prediction >= 0.5 else 1 - prediction

        # Show results
        st.markdown(f"### Prediction: **{label}**")
        st.markdown(f"Confidence: **{confidence:.2%}**")
