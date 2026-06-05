# config.py

class Config:

    OLLAMA_URL   = "http://127.0.0.1:11434"
    OLLAMA_MODEL = "gemma3:4b"

    CHROMA_PATH     = "./chroma_db"
    COLLECTION_NAME = "agriculture_tunisien"

    DATASET_PATH = "./data/dataset_final_PFE.csv"

    TOP_K                = 5  #ChromaDB retourne les 5 documents les plus similaires à la question posée
    SIMILARITY_THRESHOLD = 0.75 #seuil de similarité — si un document a une similarité inférieure à 0.75 il est ignoré — évite les documents trop éloignés de la question

    EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2" #le modèle de vectorisation — transforme le texte en vecteurs numériques — multilingue donc supporte le français et l'arabe

    # Paramètres Ollama
    NUM_PREDICT = 120 #longueur maximale de la réponse — le modèle génère maximum 120 tokens — évite les réponses trop longues et réduit le temps de réponse
    TEMPERATURE = 0.2  #créativité du modèle — entre 0 et 1 — à 0.2 le modèle est très précis et peu créatif — évite les inventions et hallucinations
    NUM_CTX     = 1024 #taille de la fenêtre de contexte — le modèle peut lire maximum 1024 tokens à la fois — inclut le prompt + le contexte + la question

    MSG_NOT_FOUND = "Je n'ai pas suffisamment d'informations pour répondre à cette question. Consultez un agronome local."
    MSG_ERROR     = "Une erreur technique s'est produite. Veuillez réessayer."