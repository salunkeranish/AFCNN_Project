import tensorflow as tf
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

dataset_path = "dataset"
img_size = (224, 224)
batch_size = 32

# Load validation dataset only
val_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=img_size,
    batch_size=batch_size
)

class_names = val_dataset.class_names
print("Class names:", class_names)

# Normalize
normalization_layer = tf.keras.layers.Rescaling(1./255)
val_dataset = val_dataset.map(lambda x, y: (normalization_layer(x), y))

# Load saved model
model = tf.keras.models.load_model("cnn_model.h5")
print("\nModel loaded successfully.\n")

# Collect true labels
y_true = []
for images, labels in val_dataset:
    y_true.extend(labels.numpy())

y_true = np.array(y_true)

# Predict
predictions = model.predict(val_dataset, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))