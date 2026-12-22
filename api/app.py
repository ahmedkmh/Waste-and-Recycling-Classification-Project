import io
import os
import json
import time
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_prep
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_prep
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_prep
from tensorflow.keras.applications.densenet import preprocess_input as densenet_prep
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_prep

app = FastAPI(
    title="Smart Recycle AI — Classification & Evaluation API",
    description="FastAPI backend supporting 5 Deep Learning models, Real-Time Webcam Classification, and Evaluation Metrics.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = (224, 224)

MODEL_CONFIGS = {
    "MobileNetV2": ("models/MobileNetV2_best.keras", mobilenet_prep),
    "EfficientNetB0": ("models/EfficientNetB0_best.keras", efficientnet_prep),
    "ResNet50": ("models/ResNet50_best.keras", resnet_prep),
    "DenseNet121": ("models/DenseNet121_best.keras", densenet_prep),
    "VGG16": ("models/VGG16_best.keras", vgg_prep),
}

LOADED_MODELS = {}
TFLITE_MODELS = {}

@app.on_event("startup")
def load_all_models():
    for name, (path, _) in MODEL_CONFIGS.items():
        if os.path.exists(path):
            LOADED_MODELS[name] = tf.keras.models.load_model(path)
            print(f"[INFO] Loaded Keras model: {name} from {path}")
        else:
            print(f"[WARNING] Model file not found: {path}")

        tflite_path = f"models/{name}_quant.tflite"
        if os.path.exists(tflite_path):
            TFLITE_MODELS[name] = tflite_path
            print(f"[INFO] Found quantized TFLite model: {tflite_path}")

def preprocess_image(image_bytes: bytes, preprocess_fn):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    image = image.resize(IMG_SIZE)
    img_uint8 = np.array(image, dtype=np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    enhanced_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB).astype(np.float32)
    processed = preprocess_fn(enhanced_rgb)
    return np.expand_dims(processed, axis=0)

@app.get("/")
def serve_frontend():
    index_path = os.path.join("frontend", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "API is running. Visit /docs for Swagger UI."}

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "loaded_models": list(LOADED_MODELS.keys()),
        "quantized_models": list(TFLITE_MODELS.keys()),
        "available_models": list(MODEL_CONFIGS.keys()),
        "classes": CLASS_NAMES
    }

@app.get("/metrics")
def get_metrics():
    metrics_path = os.path.join("docs", "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            return JSONResponse(content=json.load(f))
    return JSONResponse(content={"status": "placeholder", "message": "No docs/metrics.json found yet. Showing demo UI data."})

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("MobileNetV2")
):
    if model_name not in MODEL_CONFIGS:
        raise HTTPException(status_code=400, detail=f"Invalid model name. Available: {list(MODEL_CONFIGS.keys())}")
    if model_name not in LOADED_MODELS:
        raise HTTPException(status_code=503, detail=f"Model {model_name} not found in models/. Train its notebook first.")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file (JPG/PNG/WebP).")

    image_bytes = await file.read()
    _, preprocess_fn = MODEL_CONFIGS[model_name]
    input_tensor = preprocess_image(image_bytes, preprocess_fn)

    t0 = time.time()
    preds = LOADED_MODELS[model_name].predict(input_tensor)[0]
    latency_ms = round((time.time() - t0) * 1000, 2)

    top_3_indices = np.argsort(preds)[::-1][:3]
    top_3_results = [
        {"class": CLASS_NAMES[idx], "confidence": round(float(preds[idx]), 4)}
        for idx in top_3_indices
    ]
    return JSONResponse(content={
        "model_used": model_name,
        "latency_ms": latency_ms,
        "top_3_predictions": top_3_results
    })
