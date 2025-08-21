import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

model_paths = [
    'leaf_disease_mobilenetv2_best.keras',
    'Hot_mirror.keras',
    'K850.keras',
    'K590.keras'
]
models = [load_model(path) for path in model_paths]
img_size = (224, 224)

# Map class indices to class names:
idx_to_class = {
    0: "Avocado_Diseased",
    1: "Avocado_Healthy",
    2: "Gooseberry_Diseased",
    3: "Gooseberry_Healthy",
    4: "Lime_Diseased",
    5: "Lime_Healthy",
    6: "Tomato_Diseased",
    7: "Tomato_Healthy"
}

def predict_images(uploaded_files):
    preds = []
    for file, model in zip(uploaded_files, models):
        img = load_img(file, target_size=img_size)
        x = img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        pred = model.predict(x)[0]
        preds.append(pred)
    final_pred = np.mean(preds, axis=0)
    pred_class_index = np.argmax(final_pred)
    return pred_class_index, final_pred

st.title("Leaf Disease Multi-Spectrum Classifier")

uploaded_files = st.file_uploader(
    "Upload 4 spectrum images (one each)", 
    accept_multiple_files=True, 
    type=['jpg', 'jpeg', 'png']
)

if uploaded_files and len(uploaded_files) == 4:
    pred_class_index, class_probs = predict_images(uploaded_files)
    pred_class_name = idx_to_class.get(pred_class_index, "Unknown Class")
    st.success(f"Predicted class: {pred_class_name}")
    st.write("Class probabilities:", class_probs)
elif uploaded_files:
    st.warning("Please upload exactly 4 images.")
