# 🌆 Image Classifier

An interactive **AI-powered image classification web app** built with **Python**, **TensorFlow/Keras**, and **Streamlit**. This project allows users to upload an image and receive AI-generated predictions describing what the image contains, powered by a pretrained **MobileNetV2 convolutional neural network** trained on **ImageNet**.

---

## 🚀 Project Overview

The goal of this project is to showcase:

* How to load and use a **pretrained CNN model** for **animal** image recognition
* How to preprocess images for neural network inference
* How to deploy a machine learning model using **Streamlit**
* How to cleanly structure and explain ML-driven Python applications

The application runs locally in a browser and requires no training step, making it fast, efficient, and easy to use.

---

## 🧠 How It Works

1. User uploads an image (`.jpg` or `.png`)
2. The image is preprocessed into a format compatible with MobileNetV2
3. The pretrained model performs inference on the image
4. The top predictions (labels + confidence scores) are displayed in the UI

---

## 🛠️ Technologies Used

### **Programming Language**

* **Python 3.9+**

### **Machine Learning & Computer Vision**

* **TensorFlow / Keras** – model loading and inference
* **MobileNetV2** – lightweight CNN pretrained on ImageNet
* **OpenCV (cv2)** – image resizing
* **NumPy** – numerical array manipulation
* **Pillow (PIL)** – image loading

### **Web Framework**

* **Streamlit** – rapid UI development for ML applications

---

## 📦 Model: MobileNetV2

**MobileNetV2** is a convolutional neural network designed for efficiency and performance on devices with limited computational power.

Key characteristics:

* Pretrained on **ImageNet (1,000 classes)**
* Uses **depthwise separable convolutions**
* Optimized for speed and low memory usage
* Ideal for real-time inference

In this project, the model is used **as-is** (no fine-tuning), demonstrating transfer learning via pretrained weights.

---

## 💻 Code Walkthrough

### 1️. Model Loading

```python
def load_model():
    model = MobileNetV2(weights="imagenet")
    return model
```

* Loads a pretrained MobileNetV2 model
* Uses ImageNet weights for general-purpose image recognition
* No training required

The model is cached using `@st.cache_resource` to prevent reloading on every interaction.

---

### 2️. Image Preprocessing

```python
def preprocess_image(img):
    image = np.array(img)
    image = cv2.resize(image, (224, 224))
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)
    return image
```

Why preprocessing is required:

* MobileNetV2 expects images of size **224×224**
* Pixel values must be normalized using `preprocess_input`
* Batch dimension is required for model inference

---

### 3️. Image Classification

```python
def classify_image(model, img):
    processed_image = preprocess_image(img)
    predictions = model.predict(processed_image)
    decoded_predictions = decode_predictions(predictions, top=100)[0]
    return decoded_predictions
```

* Runs inference on the processed image
* `decode_predictions` maps numeric outputs to human-readable labels
* Returns the **top 100 predictions** with confidence scores

Includes error handling to prevent app crashes.

---

### 4️. Streamlit User Interface

```python
st.set_page_config(page_title="Image Classifier", page_icon="🌄")
st.file_uploader("Upload an Image", type=["jpg", "png"])
st.write("Upload an image and let the ai tell you what it is!")
```

```python
uploaded_file = st.file_uploader("Upload an Image", type = ["jpg", "png"])
```

UI Features:

* Image upload
* Display of uploaded image
* "Classify Image" button
* Loading spinner during inference
* Formatted prediction results

---

## ▶️ How to Run the Project

### 1️. Clone the Repository

```bash
git clone https://github.com/your-username/image-classifier-streamlit.git
cd image-classifier-streamlit
```

### 2️. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows
```

### 3️. Install Dependencies

```bash
pip install -r requirements.txt
```

**Example `requirements.txt`:**

```
streamlit
tensorflow
opencv-python
numpy
pillow
```

### 4️. Run the App

```bash
streamlit run app.py
```

The app will open automatically in your browser.

---

## 🧪 Example Output

```
Golden_retriever: 92.31%
Labrador_retriever: 4.12%
Kuvasz: 1.03%
```

Each prediction includes:

* Class label
* Confidence score

---

**Author**: HomeFries88 **Purpose**: ML & Python project **Status**: Complete & extensible 🚀