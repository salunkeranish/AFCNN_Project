import os

dataset_path = "dataset"

classes = os.listdir(dataset_path)

print("Classes found:", classes)
print("-" * 40)

for class_name in classes:
    class_path = os.path.join(dataset_path, class_name)

    if os.path.isdir(class_path):
        images = os.listdir(class_path)

        # Count only image files (ignore hidden files)
        image_files = [img for img in images if img.lower().endswith(('.png', '.jpg', '.jpeg'))]

        print(f"{class_name}: {len(image_files)} images")