from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import pyttsx3

app = Flask(__name__)

# Load AI model
model = load_model("mask_model.h5")

# Initialize voice engine
engine = pyttsx3.init()


# 🔮 Prediction function
def predict_image(img):
    img = img.convert("RGB")  # fix grayscale/RGBA issue
    img = img.resize((100, 100))
    img = np.array(img) / 255.0
    img = np.reshape(img, (1, 100, 100, 3))

    pred = model.predict(img)
    label = np.argmax(pred)
    confidence = np.max(pred) * 100

    if label == 0:
        return "Mask 😷", round(confidence, 2)
    else:
        return "No Mask ❌", round(confidence, 2)


# 🌐 Main route
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None

    if request.method == "POST":
        file = request.files["image"]
        img = Image.open(file)

        result, confidence = predict_image(img)

        # 🔊 Voice output
        engine.say(result)
        engine.runAndWait()

    return render_template("index.html", result=result, confidence=confidence)


# ▶️ Run app
if __name__ == "__main__":
    app.run(debug=True)