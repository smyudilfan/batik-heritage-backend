import os
import json
import numpy as np
import tensorflow as tf

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from io import BytesIO

app = FastAPI(title="Batik Heritage AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "model.keras")
)

with open(os.path.join(BASE_DIR, "class_names.json")) as f:
    class_names = json.load(f)

@app.get("/")
def home():
    return {"status": "online", "message": "Batik Heritage AI API"}

@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model_loaded": True,
        "total_classes": len(class_names)
    }

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    # Sama persis dengan fungsi muat_gambar() saat training
    image = ImageOps.exif_transpose(Image.open(BytesIO(image_bytes))).convert("RGB")
    image = ImageOps.pad(image, (224, 224), color="white")

    # Jangan dibagi 127.5: model sudah punya layer Rescaling sendiri
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]
    index = int(np.argmax(predictions))

    return {
        "class": str(class_names[index]),
        "confidence": float(predictions[index]),
        "predictions": {
            str(class_names[i]): float(predictions[i])
            for i in range(len(class_names))
        }
    }
