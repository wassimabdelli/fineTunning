from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional
from llama_cpp import Llama
import time
import os
import glob
from pathlib import Path

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"

# ── Modèle Local ───────────────────────────────────────────────────────────
def find_model():
    model_dir = BASE_DIR / "models"
    models = glob.glob(str(model_dir / "*.gguf"))
    if not models:
        raise FileNotFoundError(f"❌ Aucun fichier .gguf trouvé dans {model_dir}")
    return models[0]

MODEL_PATH = find_model()
print(f"Chargement du modèle local (Generator) : {MODEL_PATH}")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=os.cpu_count(),
    n_gpu_layers=-1,   # -1 = tout sur GPU si disponible
    verbose=False,
)
MODEL_LOADED = True
print("✅ Modèle local chargé !")

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "Tu es un expert en innovation et développement de produits. "
    "À partir d'un besoin utilisateur, tu proposes un produit innovant structuré ainsi :\n\n"
    "[NOM DU PRODUIT]: Un nom accrocheur et mémorable\n"
    "[PROBLÈME]: Description claire du problème résolu\n"
    "[SOLUTION]: Comment le produit résout ce problème de manière unique\n"
    "[CIBLE]: Le public principal visé\n"
    "[MODÈLE ÉCONOMIQUE]: Comment le produit génère des revenus\n"
    "[MVP]: La version la plus simple du produit à lancer en premier\n\n"
    "Réponds toujours avec ces 6 sections exactes dans cet ordre. "
    "Réponds dans la même langue que le besoin utilisateur."
)

def parse_output(raw: str) -> dict:
    """Parse la sortie du modèle en dict structuré."""
    sections = {
        "nom_du_produit": "",
        "probleme": "",
        "solution": "",
        "cible": "",
        "modele_economique": "",
        "mvp": "",
    }
    key_map = {
        "[NOM DU PRODUIT]": "nom_du_produit",
        "[PROBLÈME]": "probleme",
        "[SOLUTION]": "solution",
        "[CIBLE]": "cible",
        "[MODÈLE ÉCONOMIQUE]": "modele_economique",
        "[MVP]": "mvp",
    }
    lines = raw.strip().split("\n")
    current_key = None
    for line in lines:
        stripped = line.strip()
        matched = False
        for tag, key in key_map.items():
            if stripped.startswith(tag + ":"):
                current_key = key
                sections[key] = stripped[len(tag) + 1:].strip()
                matched = True
                break
        if not matched and current_key:
            if sections[current_key]:
                sections[current_key] += " "
            sections[current_key] += stripped

    for k in sections:
        sections[k] = sections[k].strip()
    return sections

async def generate(besoin: str, temperature: float = 0.7, max_tokens: int = 700) -> tuple[str, float]:
    """Génère un produit à partir d'un besoin. Retourne (raw_text, duration_sec)."""
    prompt = (
        f"<s>[INST] {SYSTEM_PROMPT}\n\n"
        f"Besoin utilisateur: {besoin} [/INST] "
    )

    t0 = time.time()
    response = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=0.9,
        repeat_penalty=1.1,
        stop=["</s>", "[INST]"],
    )
    duration = time.time() - t0
    raw = response["choices"][0]["text"].strip()
    return raw, duration

# ── Schemas ──────────────────────────────────────────────────────────────────
class GenerateRequest(BaseModel):
    besoin: str = Field(..., min_length=5, max_length=500)
    temperature: float = Field(default=0.7, ge=0.1, le=1.5)
    max_tokens: int = Field(default=700, ge=200, le=1500)

class ProductSection(BaseModel):
    nom_du_produit: str
    probleme: str
    solution: str
    cible: str
    modele_economique: str
    mvp: str

class GenerateResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    besoin: str
    produit: ProductSection
    raw_output: str
    duration_seconds: float
    model_loaded: bool

class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    status: str
    model_loaded: bool
    model_path: Optional[str]

# ── Routes API ───────────────────────────────────────────────────────────────
@router.get("/health", response_model=HealthResponse, tags=["Product Generator - Système"])
def health():
    return HealthResponse(
        status="ok",
        model_loaded=MODEL_LOADED,
        model_path=MODEL_PATH,
    )

@router.post("/generate", response_model=GenerateResponse, tags=["Product Generator - Génération"])
async def generate_product(req: GenerateRequest):
    try:
        raw, duration = await generate(req.besoin, req.temperature, req.max_tokens)
        parsed = parse_output(raw)
        return GenerateResponse(
            besoin=req.besoin,
            produit=ProductSection(**parsed),
            raw_output=raw,
            duration_seconds=round(duration, 2),
            model_loaded=True,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/examples", tags=["Product Generator - Génération"])
def get_examples():
    return {
        "examples": [
            "Les jeunes parents ont du mal à trouver du temps pour faire du sport.",
            "Les petites entreprises peinent à gérer leur comptabilité.",
            "Les citadins veulent cultiver leurs propres légumes mais manquent de place.",
        ]
    }

@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def web_interface():
    if not TEMPLATE_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Template not found at {TEMPLATE_PATH}")
    with open(str(TEMPLATE_PATH), "r", encoding="utf-8") as f:
        return f.read()
