
import os
import sys

import torch
import torch.nn.functional as F

from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
from torchvision import transforms

# --------------------------------------------------
# 1. Locate project and demo folders
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

# Allow Python to import CNN_build.py from Team-10
sys.path.append(PROJECT_DIR)

from CNN_build import StockCNN

# --------------------------------------------------
# 2. Model configuration
# --------------------------------------------------

MODEL_PATH = os.path.join(PROJECT_DIR, "model.pth")

DEVICE = torch.device("cpu")

CLASS_NAMES = {
    0: "DOWN",
    1: "UP"
}

# --------------------------------------------------
# 3. Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# --------------------------------------------------
# 4. Load trained CNN model
# --------------------------------------------------

model = StockCNN()

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Could not find model.pth at: {MODEL_PATH}"
    )

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print("CNN model loaded successfully!")

# --------------------------------------------------
# 5. Initialize Flask
# --------------------------------------------------

app = Flask(__name__)

# --------------------------------------------------
# 6. Display demo website
# --------------------------------------------------

@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")

# --------------------------------------------------
# 7. Predict UP or DOWN
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded."
        }), 400

    uploaded_file = request.files["image"]

    if uploaded_file.filename == "":
        return jsonify({
            "error": "No file selected."
        }), 400

    try:
        # Read uploaded image
        image = Image.open(
            uploaded_file.stream
        ).convert("RGB")

        # Apply same preprocessing as training
        image_tensor = transform(image)
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        # Run model prediction
        with torch.inference_mode():

            outputs = model(image_tensor)

            probabilities = F.softmax(
                outputs,
                dim=1
            )

            predicted_index = torch.argmax(
                probabilities,
                dim=1
            ).item()

        # Convert prediction into label
        prediction = CLASS_NAMES[predicted_index]

        confidence = (
            probabilities[0][predicted_index].item() * 100
        )

        return jsonify({
            "prediction": prediction,
            "confidence": round(confidence, 2),
            "probabilities": {
                "DOWN": round(
                    probabilities[0][0].item() * 100, 2
                ),
                "UP": round(
                    probabilities[0][1].item() * 100, 2
                )
            }
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

# --------------------------------------------------
# 8. Start Flask server
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
