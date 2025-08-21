import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array, save_img

input_dir = r"Balanced_dataset/K850"      # Original dataset path
output_dir = r"Balanced_K850"  # Output folder for balanced data
img_size = (224, 224)
target_count = 200        # Desired images per class
max_aug_per_image = 5     # Max augmentations per original image

augmentor = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

os.makedirs(output_dir, exist_ok=True)

for class_name in sorted(os.listdir(input_dir)):
    class_in_path = os.path.join(input_dir, class_name)
    class_out_path = os.path.join(output_dir, class_name)
    os.makedirs(class_out_path, exist_ok=True)

    original_files = [f for f in os.listdir(class_in_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    n_original = len(original_files)
    print(f"Processing class '{class_name}': {n_original} original images.")

    # Copy & resize original images
    for img_name in original_files:
        img = load_img(os.path.join(class_in_path, img_name), target_size=img_size)
        save_img(os.path.join(class_out_path, img_name), img)

    current_count = n_original
    if current_count >= target_count:
        print(f"Class '{class_name}' already has enough images. No augmentation needed.")
        continue

    augment_needed = target_count - current_count
    print(f"Augmenting {augment_needed} images for class '{class_name}' with max {max_aug_per_image} per original image.")

    # Augmentation loop
    aug_count_per_image = {img: 0 for img in original_files}
    i = 0
    while current_count < target_count:
        for img_name in original_files:
            if aug_count_per_image[img_name] >= max_aug_per_image:
                continue
            if current_count >= target_count:
                break

            img = load_img(os.path.join(class_in_path, img_name), target_size=img_size)
            x = img_to_array(img)
            x = x.reshape((1,) + x.shape)

            # Generate one augmented image per call
            batch = next(augmentor.flow(x, batch_size=1, save_to_dir=class_out_path,
                                       save_prefix='aug', save_format='jpg'))
            current_count += 1
            aug_count_per_image[img_name] += 1
            i += 1

        # If no more images can be augmented, break to avoid infinite loop
        if all(count >= max_aug_per_image for count in aug_count_per_image.values()):
            print("Reached max augmentations for all original images before reaching target. Stopping.")
            break

    print(f"Finished class '{class_name}': total images now {current_count}.")

print("Augmentation complete with balanced approach!")
