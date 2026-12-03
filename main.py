"""
Brinjal (Eggplant) Leaf Disease API - FastAPI + ONNX Runtime.

Run locally:   uvicorn main:app --reload
Render start:  uvicorn main:app --host 0.0.0.0 --port $PORT
"""
import io
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).parent
MODEL_PATH = os.getenv("MODEL_PATH", str(BASE / "brinjal_single.onnx"))
CLASSES_PATH = os.getenv("CLASSES_PATH", str(BASE / "classes.txt"))
IMG_SIZE = 260
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.60"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Bangla names for the 6 classes (keys must match classes.txt exactly)
BANGLA = {
    "Alternaria Leaf Spot": "অল্টারনারিয়া পাতার দাগ",
    "Cercospora Leaf Spot": "সারকোস্পোরা পাতার দাগ",
    "Downy mildew": "ডাউনি মিলডিউ",
    "Healthy": "সুস্থ পাতা",
    "Phomopsis Blight": "ফোমোপসিস ব্লাইট",
    "Powdery mildew": "পাউডারি মিলডিউ",
}

classes = Path(CLASSES_PATH).read_text(encoding="utf-8").splitlines()
classes = [c.strip() for c in classes if c.strip()]
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

app = FastAPI(title="Brinjal Leaf Disease API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your app's domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)


def preprocess(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


@app.api_route("/health", methods=["GET", "HEAD"])  # HEAD: uptime monitors use it
def health():
    return {"status": "ok", "classes": classes}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image too large (max 10 MB)")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Not a valid image file")

    logits = session.run(None, {input_name: preprocess(img)})[0][0]
    probs = softmax(logits)
    order = np.argsort(-probs)
    top = [
        {
            "label": classes[i],
            "label_bn": BANGLA.get(classes[i], classes[i]),
            "confidence": round(float(probs[i]), 4),
        }
        for i in order[:3]
    ]
    best = top[0]
    return {
        "label": best["label"],
        "label_bn": best["label_bn"],
        "confidence": best["confidence"],
        "confident": best["confidence"] >= CONF_THRESHOLD,
        "threshold": CONF_THRESHOLD,
        "top3": top,
    }


@app.api_route("/", methods=["GET", "HEAD"])
def index():
    return FileResponse(BASE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")