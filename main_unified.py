import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sys
import os

# Ajouter les chemins des dossiers au sys.path pour pouvoir importer les routeurs
sys.path.append(os.path.join(os.getcwd(), "Prompt_refiner", "prompt_refiner"))
sys.path.append(os.path.join(os.getcwd(), "product-generator-api"))

# Pour éviter les conflits d'import si les fichiers ont le même nom :
import importlib.util

def import_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

refiner_mod = import_from_path("refiner_router", os.path.join(os.getcwd(), "Prompt_refiner", "prompt_refiner", "router.py"))
generator_mod = import_from_path("generator_router", os.path.join(os.getcwd(), "product-generator-api", "router.py"))

app = FastAPI(
    title="Unified AI Models API",
    description="Une API unique regroupant le Prompt Refiner et le Product Generator.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Monter les routeurs avec des préfixes différents
app.include_router(refiner_mod.router, prefix="/refiner", tags=["Prompt Refiner"])
app.include_router(generator_mod.router, prefix="/generator", tags=["Product Generator"])

@app.get("/", tags=["Système"])
async def root():
    return {
        "message": "Bienvenue sur l'API unifiée",
        "endpoints": {
            "Prompt Refiner": "/refiner",
            "Product Generator": "/generator",
            "Documentation (Swagger)": "/docs"
        }
    }

if __name__ == "__main__":
    print("\n🚀 Serveur unifié démarré sur http://localhost:8000")
    print("📖 Accédez à la documentation Swagger sur http://localhost:8000/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
