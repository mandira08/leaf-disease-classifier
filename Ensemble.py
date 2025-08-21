import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Load your models (update paths)
model_paths = [
    'leaf_disease_mobilenetv2_best.keras',
    'Hot_mirror.keras',
    'K850.keras',
    'K590.keras'
]
models = [load_model(path) for path in model_paths]
img_size = (224, 224)

# Map class indices to readable class names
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

def predict_images(image_paths):
    preds = []
    for img_path, model in zip(image_paths, models):
        img = load_img(img_path, target_size=img_size)
        x = img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        pred = model.predict(x)[0]
        preds.append(pred)
    final_pred = np.mean(preds, axis=0)
    pred_class_index = np.argmax(final_pred)
    return pred_class_index, final_pred

def select_images():
    file_paths = filedialog.askopenfilenames(
        title="Select 4 spectrum images",
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )
    if len(file_paths) != 4:
        messagebox.showwarning(
            "Selection Error", "Please select exactly 4 images (one for each spectrum)."
        )
        return
    pred_class_index, class_probs = predict_images(file_paths)
    pred_class_name = idx_to_class.get(pred_class_index, "Unknown Class")
    messagebox.showinfo(
        "Prediction Result",
        f"Predicted class: {pred_class_name}\nProbabilities: {class_probs}"
    )

# Tkinter GUI
root = tk.Tk()
root.title("Leaf Disease Multi-Spectrum Classifier")
root.geometry("400x200")
btn = tk.Button(root, text="Select 4 Spectrum Images", command=select_images, font=('Arial', 16))
btn.pack(pady=50)
root.mainloop()
