from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()

from modules.phishing_module import PhishingDetector
from modules.deepfake_module import DeepfakeDetector
from modules.fusion_engine import FusionEngine
from database.logger import init_db, log_detection, get_history, get_stats

# ── Startup / shutdown ────────────────────────────────────────
phishing_detector = None
deepfake_detector = None
fusion_engine     = FusionEngine()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global phishing_detector, deepfake_detector
    await init_db()
    print("✅ Database initialized")

    phishing_path = os.getenv('PHISHING_MODEL_PATH', 'models/phishing_model.pkl')
    deepfake_path  = os.getenv('DEEPFAKE_MODEL_PATH',  'models/deepfake_model.h5')

    phishing_detector = PhishingDetector(phishing_path)
    print("✅ Phishing model loaded")

    if os.path.exists(deepfake_path):
        deepfake_detector = DeepfakeDetector(deepfake_path)
        print("✅ Deepfake model loaded")
    else:
        print("⚠️  Deepfake model not found — image analysis disabled")

    yield
    print("👋 Shutting down")

# ── App ───────────────────────────────────────────────────────
app = FastAPI(
    title="CyberShield API",
    description="AI-powered phishing + deepfake detection",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "phishing_model": phishing_detector is not None,
        "deepfake_model":  deepfake_detector  is not None
    }

@app.post("/analyze/url")
async def analyze_url(url: str = Form(...)):
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    try:
        phishing_result = phishing_detector.predict(url)
        fusion_result   = fusion_engine.analyze(phishing_result=phishing_result)
        await log_detection('url', fusion_result, url=url)
        return {
            "phishing": phishing_result,
            "fusion":   fusion_result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/url/explain")
async def explain_url(url: str = Form(...)):
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    try:
        explanation = phishing_detector.explain(url)
        return {"url": url, "explanation": explanation}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    if deepfake_detector is None:
        raise HTTPException(status_code=503, detail="Deepfake model not loaded yet")
    allowed = {'image/jpeg', 'image/png', 'image/jpg', 'image/webp'}
    if file.content_type not in allowed:
        raise HTTPException(status_code=400, detail="Only JPG/PNG images allowed")
    try:
        contents = await file.read()
        deepfake_result = deepfake_detector.predict(contents)
        gradcam_b64     = deepfake_detector.gradcam(contents)
        fusion_result   = fusion_engine.analyze(deepfake_result=deepfake_result)
        await log_detection('image', fusion_result, filename=file.filename)
        return {
            "deepfake": deepfake_result,
            "gradcam":  gradcam_b64,
            "fusion":   fusion_result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/combined")
async def analyze_combined(
    url:  str        = Form(...),
    file: UploadFile = File(...)
):
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    try:
        phishing_result = phishing_detector.predict(url)
        contents        = await file.read()
        deepfake_result = deepfake_detector.predict(contents) if deepfake_detector else None
        gradcam_b64     = deepfake_detector.gradcam(contents) if deepfake_detector else None
        fusion_result   = fusion_engine.analyze(
            phishing_result=phishing_result,
            deepfake_result=deepfake_result
        )
        await log_detection('combined', fusion_result, url=url, filename=file.filename)
        return {
            "phishing": phishing_result,
            "deepfake": deepfake_result,
            "gradcam":  gradcam_b64,
            "fusion":   fusion_result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history")
async def history(limit: int = 50):
    return await get_history(limit)

@app.get("/stats")
async def stats():
    return await get_stats()

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)