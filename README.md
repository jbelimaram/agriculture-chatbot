# chatbot agricole tunisien

chatbot intelligent dédié aux agriculteurs tunisiens.
il répond aux questions sur l'irrigation, les maladies des plantes et le rendement agricole.

---

## technologies utilisées

- **ollama** : modèle de langage local (gemma3:4b)
- **chromadb** : base de données vectorielle
- **sentence-transformers** : vectorisation des questions
- **fastapi** : api backend
- **dataset** : 9137 questions/réponses agricoles en français

---

## architecture du projet

```
chatbot/
├── data/
│   └── dataset_final_PFE.csv
├── chroma_db/              ← généré automatiquement
├── config.py               ← configuration globale
├── rag_engine.py           ← moteur de recherche RAG
├── create_chroma.py        ← indexation du dataset
├── app.py                  ← api fastapi
├── requirements.txt
└── README.md
```

---

## installation

```bash
pip install -r requirements.txt
```

---

## démarrage

**étape 1 — indexer le dataset (une seule fois)**
```bash
python create_chroma.py
```

**étape 2 — démarrer le chatbot**
```bash
python app.py
```

le serveur démarre sur : http://localhost:8002

---

## utilisation de l'api

**poser une question**
```
GET http://localhost:8002/chat?question=comment irriguer les tomates
```

**réponse**
```json
{
  "question"  : "comment irriguer les tomates",
  "reponse"   : "les tomates nécessitent un arrosage régulier...",
  "categorie" : "irrigation",
  "source"    : "dataset"
}
```



## comment ça fonctionne

```
question de l'agriculteur
        ↓
détection de la catégorie
        ↓
recherche dans chromadb (RAG)
        ↓
envoi du contexte à ollama
        ↓
réponse générée par gemma3:1b
        ↓
réponse retournée à l'utilisateur
```

---

## auteur

projet de fin d'études — agriculture 4.0