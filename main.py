import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image

def load_model():
    # MobileNetV2 is know as a convolutional neural network
    # it employs a specific technique to import images
    # it uses weights (weights tell the pretrained model what kind of recognition we are doing)
    # here we'll use image recognition
    model = MobileNetV2(weights = "imagenet")
    return model

# function processes image into a format that the LLM can analyze
def preprocess_image(img):
    # converts image into an array of numbers
    image = np.array(img)

    # converts image into size that MobileNetV2 can accept
    image = cv2.resize(image, (224, 224))

    # formats the image to be prepared to be sent to MobileNetV2
    image = preprocess_input(image)

    # breaks the image into small pieces
    image = np.expand_dims(image, axis=0)

    return image

def classify_image(model, img):
    try:
        processed_image = preprocess_image(img)
        predictions = model.predict(processed_image)
        decoded_predictions = decode_predictions(predictions, top=100)[0]

        return decoded_predictions
    except Exception as e:
        st.error(f"Error classifying image: {str(e)}")

        return None

def main():
    st.set_page_config(page_title = "Image Classifier", page_icon = "🌄", layout = "centered")
    st.title("Image Classifier")
    st.write("Upload an image and let the ai tell you what it is!")

    @st.cache_resource
    
    def load_cached_model():
        return load_model()
    
    model = load_cached_model()

    uploaded_file = st.file_uploader("Upload an Image", type = ["jpg", "png"])

    if uploaded_file is not None:
        image = st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

        btn = st.button("Classify Image!")

        if btn:
            with st.spinner("Examining Image..."):
                image = Image.open(uploaded_file)
                predictions = classify_image(model, image)

                if predictions:
                    st.subheader("Preditions: ")

                    for _, label, score in predictions:
                        st.write(f"**{label}**: {score:2%}")


if __name__ == "__main__":
    main()
