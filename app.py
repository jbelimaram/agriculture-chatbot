# app.py

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from config import Config
from rag_engine import RagEngine

# Modèle de données pour les requêtes POST
class QuestionRequest(BaseModel):
    question: str
    page: str = "general"
    contexte: dict = None

class QuestionResponse(BaseModel):
    reponse: str
    categorie: str
    trouve: bool

# Initialisation
config = Config()
rag = RagEngine()

app = FastAPI(title="Chatbot Agricole Tunisien", version="2.0")

# ==================== CONFIGURATION CORS CORRECTE ====================
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8100",
        "http://127.0.0.1:8100",
        "http://localhost:4200",
        "http://127.0.0.1:4200",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# ==================== ROUTES POST ====================

@app.post("/chat/irrigation", response_model=QuestionResponse)
async def chat_irrigation(request: QuestionRequest):
    """Route POST pour les questions d'irrigation"""
    reponse = rag.generer_reponse(request.question)
    return QuestionResponse(
        reponse=reponse,
        categorie="irrigation",
        trouve=True
    )

@app.post("/chat/maladies", response_model=QuestionResponse)
async def chat_maladies(request: QuestionRequest):
    """Route POST pour les questions de maladies"""
    reponse = rag.generer_reponse(request.question)
    return QuestionResponse(
        reponse=reponse,
        categorie="maladie",
        trouve=True
    )

@app.post("/chat/rendement", response_model=QuestionResponse)
async def chat_rendement(request: QuestionRequest):
    """Route POST pour les questions de rendement"""
    reponse = rag.generer_reponse(request.question)
    return QuestionResponse(
        reponse=reponse,
        categorie="rendement",
        trouve=True
    )

@app.post("/chat/general", response_model=QuestionResponse)
async def chat_general(request: QuestionRequest):
    """Route POST pour les questions générales"""
    reponse = rag.generer_reponse(request.question)
    return QuestionResponse(
        reponse=reponse,
        categorie="general",
        trouve=True
    )

@app.post("/chat", response_model=QuestionResponse)
async def chat(request: QuestionRequest):
    """Route POST principale"""
    reponse = rag.generer_reponse(request.question)
    return QuestionResponse(
        reponse=reponse,
        categorie=request.page,
        trouve=True
    )

# ==================== ROUTE GET POUR TEST ====================

@app.get("/")
def home():
    return {
        "message": "chatbot agricole tunisien",
        "statut": "pret",
        "methodes": ["GET", "POST"]
    }

@app.get("/test")
def test():
    return {"message": "CORS fonctionne!"}

if __name__ == "__main__":
    import uvicorn
    print("🚀 Démarrage du chatbot agricole tunisien...")
    print("📍 Serveur sur: http://localhost:8002")
    print("✅ CORS configuré pour: http://localhost:8100")
    uvicorn.run(app, host="0.0.0.0", port=8002)