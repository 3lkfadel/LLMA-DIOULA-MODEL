"""
LLMA DIOULA MODEL — API FastAPI
Sert le modèle fine-tuné pour la langue Dioula via HTTP.

Endpoints :
  POST /translate   — Traduction français ↔ dioula
  POST /chat        — Conversation libre
  GET  /health      — Vérification de santé
  GET  /info        — Informations sur le modèle
"""

import os
import time
import logging
from contextlib import asynccontextmanager
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

load_dotenv()

# ── Configuration ────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "./models/dioula_llama_finetuned")
BASE_MODEL  = os.getenv("BASE_MODEL", "meta-llama/Llama-3.2-1B-Instruct")
API_PORT    = int(os.getenv("API_PORT", 8000))
LOG_LEVEL   = os.getenv("LOG_LEVEL", "INFO")

logging.basicConfig(level=getattr(logging, LOG_LEVEL))
logger = logging.getLogger(__name__)

# ── Modèle global ────────────────────────────────────────────
model_pipeline = None

SYSTEM_PROMPT = """Tu es un assistant spécialisé dans la langue Dioula (Julakan),
parlée en Côte d'Ivoire. Tu traduis entre le français et le dioula,
expliques la grammaire et réponds aux questions sur cette langue.
La structure grammaticale du dioula est SOV (Sujet-Objet-Verbe)."""


# ── Lifespan (chargement du modèle au démarrage) ─────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_pipeline
    logger.info(f"Chargement du modèle depuis : {MODEL_PATH}")
    start = time.time()

    # Détecter le device
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
    else:
        device = "cpu"
        dtype = torch.float32

    logger.info(f"Device : {device}")

    try:
        model_dir = MODEL_PATH if os.path.exists(MODEL_PATH) else BASE_MODEL
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        if device != "cuda":
            model = model.to(device)

        model_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=0 if device == "cuda" else -1,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
        )
        logger.info(f"Modèle chargé en {time.time() - start:.1f}s")
    except Exception as e:
        logger.error(f"Erreur de chargement : {e}")
        raise

    yield  # L'API est prête

    logger.info("Arrêt de l'API")


# ── Application ───────────────────────────────────────────────
app = FastAPI(
    title="LLMA Dioula API",
    description="API de traduction et assistance pour la langue Dioula",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schémas ───────────────────────────────────────────────────
class TranslationRequest(BaseModel):
    text: str
    direction: str = "fr_to_dioula"  # "fr_to_dioula" | "dioula_to_fr"
    max_tokens: Optional[int] = 256


class ChatRequest(BaseModel):
    message: str
    history: Optional[list] = []
    max_tokens: Optional[int] = 512


class TranslationResponse(BaseModel):
    translation: str
    direction: str
    model: str
    latency_ms: float


class ChatResponse(BaseModel):
    response: str
    model: str
    latency_ms: float


# ── Endpoints ─────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model_pipeline is not None,
        "device": str(next(model_pipeline.model.parameters()).device) if model_pipeline else None,
    }


@app.get("/info")
def info():
    return {
        "model_path": MODEL_PATH,
        "base_model": BASE_MODEL,
        "language": "Dioula (Julakan)",
        "capabilities": ["translation_fr_dioula", "translation_dioula_fr", "grammar", "chat"],
    }


@app.post("/translate", response_model=TranslationResponse)
def translate(req: TranslationRequest):
    if model_pipeline is None:
        raise HTTPException(503, "Modèle non chargé")

    if req.direction == "fr_to_dioula":
        instruction = f"Traduis cette phrase du français en dioula : {req.text}"
    elif req.direction == "dioula_to_fr":
        instruction = f"Traduis cette phrase du dioula en français : {req.text}"
    else:
        raise HTTPException(400, "direction invalide : utiliser 'fr_to_dioula' ou 'dioula_to_fr'")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]

    start = time.time()
    result = model_pipeline(messages, max_new_tokens=req.max_tokens)
    latency = (time.time() - start) * 1000

    translation = result[0]["generated_text"][-1]["content"]

    return TranslationResponse(
        translation=translation,
        direction=req.direction,
        model=MODEL_PATH,
        latency_ms=round(latency, 1),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if model_pipeline is None:
        raise HTTPException(503, "Modèle non chargé")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in req.history:
        messages.append(turn)
    messages.append({"role": "user", "content": req.message})

    start = time.time()
    result = model_pipeline(messages, max_new_tokens=req.max_tokens)
    latency = (time.time() - start) * 1000

    response = result[0]["generated_text"][-1]["content"]

    return ChatResponse(
        response=response,
        model=MODEL_PATH,
        latency_ms=round(latency, 1),
    )


# ── Lancement direct ─────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=API_PORT,
        reload=False,
        workers=1,
    )
