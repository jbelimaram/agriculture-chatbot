# AgriTunisie — Chatbot agricole (RAG)

Assistant conversationnel pour les agriculteurs tunisiens. Il répond aux questions sur l'**irrigation**, les **maladies des plantes** et le **rendement agricole**. Il fait partie de **AgriTunisie**, application intelligente d'agriculture 4.0 réalisée dans le cadre de mon projet de fin d'études (ISI Médenine, 2026).

> Back-end : [agriculture-backend](https://github.com/jbelimaram/agriculture-backend) · Front-end : [agriculture-frontend](https://github.com/jbelimaram/agriculture-frontend)

## Fonctionnement (RAG)

Le chatbot suit une approche **RAG** (Retrieval-Augmented Generation) : il cherche d'abord des réponses fiables dans une base de connaissances, puis s'en sert pour générer sa réponse.

    Question de l'agriculteur
            ↓
    Filtrage des questions hors sujet
            ↓
    Vectorisation de la question (Sentence-Transformers)
            ↓
    Recherche des 5 documents les plus proches dans ChromaDB
            ↓
    Construction du prompt avec ce contexte
            ↓
    Génération de la réponse par Gemma 3 (Ollama, en local)
            ↓
    Vérification de la réponse, puis envoi à l'utilisateur

## Points clés
- **Base de connaissances** : 9 137 questions-réponses agricoles en français.
- **Embeddings multilingues** : `paraphrase-multilingual-MiniLM-L12-v2`.
- **Recherche sémantique** : les 5 documents les plus proches, avec un seuil de similarité de 0,75.
- **LLM local** : Gemma 3 (4B) via Ollama, avec une température de 0,2 pour limiter les hallucinations.
- **Garde-fous** :
  - les questions trop courtes ou sans lien avec l'agriculture sont rejetées ;
  - les réponses vides, trop longues ou générées en anglais sont corrigées ;
  - sans information suffisante, le chatbot conseille de consulter un agronome au lieu d'inventer une réponse.

## Technologies
Python · FastAPI · Ollama (Gemma 3) · ChromaDB · Sentence-Transformers · Pandas

## Structure
    agriculture-chatbot/
    ├── data/dataset_final_PFE.csv   # Base de questions-réponses
    ├── chroma_db/                   # Base vectorielle (générée automatiquement)
    ├── config.py                    # Configuration (modèle, seuils, chemins)
    ├── create_chroma.py             # Indexation du dataset dans ChromaDB
    ├── rag_engine.py                # Moteur RAG (recherche + génération)
    ├── app.py                       # API FastAPI
    └── requirements.txt

## Installation
Prérequis : Python 3.10 ou plus, et [Ollama](https://ollama.com) installé.

    git clone https://github.com/jbelimaram/agriculture-chatbot.git
    cd agriculture-chatbot
    pip install -r requirements.txt
    ollama pull gemma3:4b

## Lancement
1. Indexer la base de connaissances (une seule fois) :

       python create_chroma.py

2. Démarrer l'API :

       python app.py

L'API est disponible sur http://localhost:8002, et sa documentation sur http://localhost:8002/docs

## Utilisation de l'API

| Méthode | Route | Rôle |
|---|---|---|
| POST | `/chat` | Question générale (catégorie détectée automatiquement) |
| POST | `/chat/irrigation` | Question sur l'irrigation |
| POST | `/chat/maladies` | Question sur les maladies des plantes |
| POST | `/chat/rendement` | Question sur le rendement |

Exemple de requête :

    POST http://localhost:8002/chat
    Content-Type: application/json

    { "question": "Comment irriguer les tomates en été ?" }

Exemple de réponse :

    {
      "reponse": "Les tomates ont besoin d'un arrosage régulier...",
      "categorie": "irrigation"
    }

## Auteure
[Maram Jbeli](https://github.com/jbelimaram), projet de fin d'études, mention Excellent.
