
import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Load Model
model = load_model("alzheimer-detection.h5")

IMG_SIZE = (128, 128)

# Custom CSS
st.markdown("""
<style>
.title {
    color: #FF5733;
    font-size: 40px;
    font-weight: bold;
    text-align: center;
}

.text {
    color: #EFA18A;
    font-size: 18px;
    text-align: center;
}

.prediction {
    color: #FF5733;
    font-size: 24px;
    font-weight: bold;
    text-align: center;
}

.confidence {
    color: green;
    font-size: 20px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 class='title'>Alzheimer's Disease Prediction</h1>", unsafe_allow_html=True)

st.markdown("""
<p class='text'>
Upload an MRI brain image to predict the Alzheimer's disease stage.
</p>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Upload MRI Image")
uploaded_file = st.sidebar.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

# Image Preprocessing
def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    img_array = np.array(image)

    # Normalize
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

# Prediction Function
def predict(image):
    img_array = preprocess_image(image)

    prediction = model.predict(img_array, verbose=0)

    predicted_idx = np.argmax(prediction)

    confidence = float(np.max(prediction) * 100)

    return predicted_idx, confidence

# Class Labels
class_labels = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented"
]

# Main Logic
if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded MRI Image",
        use_container_width=True
    )

    predicted_idx, confidence = predict(image)

    predicted_label = class_labels[predicted_idx]

    st.markdown(
        f"<p class='prediction'>Prediction: {predicted_label}</p>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"<p class='confidence'>Confidence: {confidence:.2f}%</p>",
        unsafe_allow_html=True
    )

else:
    st.sidebar.info("Please upload an MRI image.")
