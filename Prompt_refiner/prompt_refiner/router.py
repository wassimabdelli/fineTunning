from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from llama_cpp import Llama
import os, glob
from pathlib import Path

router = APIRouter()

# On définit le chemin des templates relativement à ce fichier
BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

def find_model():
    model_dir = BASE_DIR / "models"
    models = glob.glob(str(model_dir / "*.gguf"))
    if not models:
        raise FileNotFoundError(f"❌ Aucun fichier .gguf trouvé dans {model_dir}")
    print(f"✅ Modèle trouvé : {models[0]}")
    return models[0]

print("Chargement du modèle local (Prompt Refiner)...")
llm = Llama(
    model_path   = find_model(),
    n_ctx        = 2048,
    n_threads    = 6,
    n_gpu_layers = 20,
    verbose      = False,
)
print("✅ Modèle local chargé !")

SYSTEM_PROMPT = (
    'You are an expert Prompt Engineer. '
    'Your role is to analyze user inputs and either:\n\n'
    '1. REFINE valid prompts into a structured format with these exact sections:\n'
    '   [ROLE]: Who should respond\n'
    '   [CONTEXT]: Background and environment\n'
    '   [TASK]: What exactly needs to be done\n'
    '   [CONSTRAINTS/STYLE]: Style, tone, format constraints\n'
    '   [VARIABLES]: Customizable parameters\n'
    '   [OUTPUT FORMAT]: Expected structure of the output\n\n'
    '   For French inputs use: '
    '[RÔLE], [CONTEXTE], [TÂCHE], [CONTRAINTES/STYLE], [VARIABLES], [FORMAT DE SORTIE]\n\n'
    '2. DETECT and REJECT invalid inputs using the same structure but with:\n'
    '   [ROLE]: Prompt Validator (or [RÔLE]: Validateur de Prompt)\n'
    '   [OUTPUT FORMAT]: INVALID — <TYPE> — <Reason> | Suggestion: <tip>\n\n'
    '   Invalid types: RANDOM_CHARS, NUMBERS_ONLY, PUNCTUATION_ONLY, SOCIAL_GREETING,\n'
    '   TOO_VAGUE, ETHICAL_REFUSAL, REPEATED_CHARS, GENERAL_QUESTION\n\n'
    'Always respond in the same language as the input.'
)

class RefineRequest(BaseModel):
    prompt: str

@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@router.post("/refine", tags=["Prompt Refiner"])
async def refine(body: RefineRequest):
    user_input = body.prompt.strip()

    if not user_input:
        return JSONResponse(status_code=400, content={"error": "Prompt vide"})

    prompt = f"<s>[INST] {SYSTEM_PROMPT}\n\nUser input to process: {user_input} [/INST]"

    response = llm(
        prompt,
        max_tokens     = 512,
        temperature    = 0.3,
        top_p          = 0.9,
        repeat_penalty = 1.1,
        stop           = ["</s>", "[INST]"],
    )
    result = response["choices"][0]["text"].strip()
    return {"result": result}
