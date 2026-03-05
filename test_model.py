from tensorflow.keras.models import load_model
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("cnn_model.h5")
print("Model Loaded Successfully")

# Class labels (same order as training)
class_names = ["COVID", "NORMAL", "PNEUMONIA"]

# Load image
img = image.load_img("test_xray.png", target_size=(224,224))

# Convert image to array
img_array = image.img_to_array(img)

# Normalize image
img_array = img_array / 255.0

# Expand dimensions
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)

# Get predicted class
predicted_class = class_names[np.argmax(prediction)]

print("Prediction:", predicted_class)

# Show image
plt.imshow(img)
plt.title("Prediction: " + predicted_class)
plt.axis("off")
plt.show()