import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("brain_tumor_model.h5")

classes = ["glioma","meningioma","notumor","pituitary"]
def predict_brain_tumor(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img,(224,224))
    img = img/255.0
    img = np.reshape(img,(1,224,224,3))

    pred = model.predict(img)
    result = classes[np.argmax(pred)]

    print("Prediction:", result)
    return result