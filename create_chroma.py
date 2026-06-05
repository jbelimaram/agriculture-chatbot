import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from config import Config

# Chargement de la configuration globale du projet
config = Config()

# ÉTAPE 1 — Chargement du dataset CSV
df = pd.read_csv(config.DATASET_PATH)
print(f"dataset chargé : {len(df)} lignes")

# ÉTAPE 2 — Chargement du modèle de vectorisation
# SentenceTransformer transforme le texte en vecteurs numériques
# Le modèle multilingue supporte le français et l'arabe

modele = SentenceTransformer(config.EMBEDDING_MODEL)

# ÉTAPE 3 — Connexion à ChromaDB
client = chromadb.PersistentClient(path=config.CHROMA_PATH)

# ÉTAPE 4 — Suppression de l'ancienne collection
# Si une collection existe déjà on la supprime pour repartir à zéro
# Cela évite les doublons lors d'une réindexation
try:
    client.delete_collection(config.COLLECTION_NAME)
    print("ancienne collection supprimée")
except:
    # Si la collection n'existe pas encore on ignore l'erreur
    pass

# ============================================================
# ÉTAPE 5 — Création de la nouvelle collection
# ============================================================
# hnsw:space cosine = mesure de similarité par cosinus
# Le cosinus mesure l'angle entre deux vecteurs
# Plus l'angle est petit plus les textes sont similaires
collection = client.create_collection(
    name=config.COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

# ÉTAPE 6 — Préparation des données à indexer

textes    = []  # liste des textes combinés question + réponse
metadatas = []  # liste des métadonnées (catégorie)
ids       = []  # liste des identifiants uniques

for i, row in df.iterrows():
    # Combinaison de la question et la réponse en un seul texte
    # Cela permet à ChromaDB de chercher par question OU par réponse
    texte = f"question: {row['question']} reponse: {row['reponse']}"
    textes.append(texte)

    # Métadonnée : catégorie du document (irrigation/maladie/rendement)
    metadatas.append({"categorie": row["categorie"]})

    # Identifiant unique pour chaque document
    ids.append(f"doc_{i}")

# ÉTAPE 7 — Indexation par lots (batch)
# On indexe par lots de 500 documents pour éviter les problèmes de mémoire

batch_size = 500

for i in range(0, len(textes), batch_size):

    # Découpage en lot de 500
    batch_textes = textes[i:i+batch_size]
    batch_meta   = metadatas[i:i+batch_size]
    batch_ids    = ids[i:i+batch_size]

    # Vectorisation — transformation du texte en vecteurs numériques
    # C'est ici que SentenceTransformer fait son travail
    embeddings = modele.encode(batch_textes).tolist()

    # Ajout du lot dans ChromaDB avec embeddings + textes + métadonnées
    collection.add(
        embeddings=embeddings,  # vecteurs numériques
        documents=batch_textes, # textes originaux
        metadatas=batch_meta,   # catégories
        ids=batch_ids           # identifiants uniques
    )

    print(f"batch {i//batch_size + 1} ajouté : {len(batch_textes)} documents")

# ÉTAPE 8 — Confirmation de l'indexation
print(f"terminé : {collection.count()} documents indexés dans chromadb")