# api/predict.py
import os
import tempfile
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Se o .keras estiver na raiz do repo (fora de /api), sobe um nível:
MODEL_PATH = os.path.join(BASE_DIR, "..", "modelo602020.keras")
TARGET_SIZE = (224, 224)
CLASS_MAP = {0: "biological", 1: "clothes", 2: "shoes", 3: "trash"}

app = FastAPI(title="Garbage Classifier API")

# CORS: em produção, substitui pelo domínio do teu frontend
ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOW_ORIGINS if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-load para reduzir cold start
_model = None
def get_model():
    global _model
    if _model is None:
        # Nota: se usares storage externo, faz download para /tmp e carrega daí
        _model = load_model(MODEL_PATH)
    return _model

def preprocess_image(file_path: str):
    img = load_img(file_path, target_size=TARGET_SIZE)
    arr = img_to_array(img)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # guarda upload num ficheiro temp
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        x = preprocess_image(tmp_path)
        m = get_model()
        preds = m.predict(x)
        class_idx = int(np.argmax(preds, axis=1)[0])
        class_name = CLASS_MAP.get(class_idx, "unknown")
        conf = float(np.max(preds))
        return JSONResponse(content={"class": class_name, "confidence": conf})
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

# ⚠️ Não incluir __main__ / uvicorn / ngrok na Vercel
