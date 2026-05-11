import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("digit_model.h5")

# Load image
img = image.load_img(
    "digit.png",
    color_mode='grayscale',
    target_size=(28,28)
)

img_array = image.img_to_array(img)

# Normalize
img_array = img_array / 255.0

# Reshape
img_array = img_array.reshape(1,28,28,1)

# Predict
prediction = model.predict(img_array)

digit = np.argmax(prediction)

print(f"Predicted Digit: {digit}")

# Show image
plt.imshow(img_array.reshape(28,28), cmap='gray')
plt.title(f"Prediction: {digit}")
plt.axis('off')
plt.show()