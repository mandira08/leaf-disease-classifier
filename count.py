import os

# Path to your spectral band folder (change it accordingly)
band_folder = r"Balanced_BIR"

# List subfolders inside the band folder
class_folders = [f for f in os.listdir(band_folder) if os.path.isdir(os.path.join(band_folder, f))]

print(f"Counting images in each class folder inside {band_folder}:\n")

for class_name in class_folders:
    class_path = os.path.join(band_folder, class_name)
    # Count number of image files in the folder (adjust extensions if needed)
    image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"{class_name}: {len(image_files)} images")
