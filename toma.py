import numpy as np
import tensorflow as tf
import cv2 as cv

def load_model():
    model = tf.keras.models.load_model('toma.h5')  # Replace with your model file path
    return model

# Function to preprocess the image
def preprocess_image(image_path):
    # Load the image using OpenCV
    image = cv.imread(image_path)
    if image is not None:
        image = cv.resize(image, (96, 96))
        image = image / 255.0
        image = np.expand_dims(image, axis=0)
        return image.astype(np.float32)
    else:
        print("Error: Image could not be loaded.")
        return None

# Function to predict disease
def predict_disease(image_path):
    # Load the model
    model = load_model()
    
    # Preprocess the image
    image = preprocess_image(image_path)
    if image is None:
        return "Error: Image could not be processed."

    predictions = model.predict(image)
    predicted_class = np.argmax(predictions, axis=1)[0]


    disease_classes = ["Bacterial Spot", "Early Blight", "Late Blight", "Septoria Leaf Spot", "Yellow Leaf Curl Virus", "Healthy"]

    disease_name = disease_classes[predicted_class]
    
    return f"Disease detected: {disease_name}"


image_path = '/Users/godenaan/Downloads/Barth/dataset images/Test/Healthy/2e485f1d-5aa5-4d56-8733-9625ed4d000c___GH_HL Leaf 344_flipTB.JPG'
disease = predict_disease(image_path)
print(disease)
