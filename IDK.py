import os

data_dir = r"C:/Users/MANDIRA/OneDrive/Desktop/PLANT_LEAF_DISEASE/Balanced BlueIR"
class_names = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
print(f"Classes found: {class_names} (count = {len(class_names)})")
