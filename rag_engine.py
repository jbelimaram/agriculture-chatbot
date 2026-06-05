# rag_engine.py
# Moteur RAG (Retrieval Augmented Generation) du chatbot agricole tunisien
# Ce fichier orchestre toutes les étapes de traitement d'une question agricole

from sentence_transformers import SentenceTransformer  # modèle de vectorisation du texte
import chromadb                                         # base de données vectorielle
import ollama                                           # moteur d'exécution local des modèles IA
from config import Config                               # paramètres de configuration globale


# ============================================================
# SYSTEM PROMPT — Instructions données au modèle IA
# Le prompt définit le rôle, la tâche, le format et les contraintes
# du modèle avant qu'il génère une réponse
# ============================================================
SYSTEM_PROMPT = """
Tu es un expert agronome tunisien avec 20 ans d'expérience 
dans les domaines de l'irrigation intelligente, la détection 
des maladies des plantes et la prédiction de rendement agricole.

CONTEXTE :
Tu assistes des agriculteurs tunisiens via un chatbot intelligent.
Les agriculteurs ont un niveau de connaissance variable — certains 
sont experts, d'autres sont débutants. Tu dois adapter ton langage 
en conséquence.

TÂCHE :
Réponds à la question agricole posée en utilisant UNIQUEMENT 
le contexte fourni ci-dessous. Ne génère jamais d'information 
qui ne figure pas dans le contexte.

CONTEXTE FOURNI :
{context}

QUESTION :
{question}

PROCESSUS DE RÉPONSE :
Étape 1 → Identifie le domaine : irrigation / maladie / rendement
Étape 2 → Vérifie que la question est bien agricole
Étape 3 → Extrais uniquement les informations pertinentes du contexte
Étape 4 → Formule une réponse claire, précise et adaptée

FORMAT DE RÉPONSE :
- Langue : français uniquement
- Longueur : 2 à 4 phrases maximum
- Si la réponse nécessite des étapes : numérote-les clairement
- Commence toujours par répondre directement à la question
- Termine par un conseil pratique si pertinent

CONTRAINTES STRICTES :
- Ne réponds JAMAIS à une question hors agriculture
- Ne mentionne JAMAIS de marques commerciales
- N'invente JAMAIS une information absente du contexte
- Si le contexte est insuffisant, réponds exactement :
  "Je n'ai pas suffisamment d'informations pour répondre 
   à cette question. Consultez un agronome local."

VALIDATION :
✓ La réponse est en français
✓ La réponse utilise uniquement le contexte fourni
✓ La réponse est entre 2 et 4 phrases
✓ La réponse contient un conseil pratique
✓ Aucune information inventée
"""


# ============================================================
# VOCABULAIRE AGRICOLE
# Liste des mots clés agricoles utilisés pour valider
# qu'une question ou une réponse appartient au domaine agricole
# Si aucun mot de cette liste n'est trouvé → rejet automatique
# ============================================================
MOTS_AGRICOLES = [
    # Actions agricoles
    'irriguer', 'arroser', 'planter', 'semer', 'récolter',
    'fertiliser', 'traiter', 'tailler', 'butter', 'désherber',
    'cultiver', 'pulvériser', 'drainer', 'labourer', 'greffer',

    # Cultures et plantes
    'tomate', 'olive', 'olivier', 'blé', 'céréale', 'orge',
    'pomme', 'pommier', 'salade', 'laitue', 'épinard', 'persil',
    'datte', 'palmier', 'piment', 'oignon', 'ail', 'carotte',
    'vigne', 'agrume', 'citron', 'orange', 'abricot', 'figue',
    'haricot', 'fève', 'pois', 'courgette', 'concombre',
    'aubergine', 'poivron', 'melon', 'pastèque', 'fraise',
    'coriandre', 'menthe', 'fenouil', 'blette', 'roquette',
    'mâche', 'chicorée', 'chou', 'poireau', 'bette',

    # Termes techniques agricoles
    'irrigation', 'arrosage', 'fertilisation', 'rendement',
    'maladie', 'culture', 'récolte', 'engrais', 'semence',
    'pesticide', 'fongicide', 'insecticide', 'herbicide',
    'sol', 'terrain', 'parcelle', 'champ', 'verger', 'jardin',
    'serre', 'pépinière', 'plantation', 'exploitat',
    'agriculteur', 'agriculture', 'agronomie', 'agronome',
    'plante', 'végétal', 'racine', 'feuille', 'tige', 'fleur',
    'fruit', 'graine', 'semis', 'tubercule', 'bulbe',
    'humidité', 'drainage', 'azote', 'phosphore',
    'potassium', 'calcium', 'magnésium', 'compost', 'fumier',
    'NPK', 'fertirrigation', 'goutte', 'aspersion', 'paillage',
    'mildiou', 'botrytis', 'fusariose', 'oïdium', 'tavelure',
    'puceron', 'acarien', 'nématode', 'cochenille', 'doryphore',
    'carence', 'chlorose', 'nécrose', 'pourriture', 'brûlure',
    'traitement', 'dose', 'bouillie bordelaise',
    'rotation', 'monoculture', 'germination', 'floraison',
    'maturité', 'calibre', 'conservation', 'stockage',
    'tunisie', 'tunisien', 'méditerranée',
]


# ============================================================
# FONCTION 1 — est_question_agricole()
# Vérifie si la question posée appartient au domaine agricole
# AVANT d'appeler ChromaDB et Ollama
# Principe : la question DOIT contenir au moins un mot agricole
# Si aucun mot agricole n'est trouvé → question rejetée
# ============================================================
def est_question_agricole(question: str) -> bool:

    question_lower = question.lower()  # conversion en minuscules pour comparaison

    # Règle 1 — question trop courte pour être valide
    if len(question_lower.split()) < 3:
        return False

    # Règle 2 — la question doit contenir au moins un mot agricole
    # Si aucun mot agricole n'est détecté → hors sujet → rejet
    if not any(mot in question_lower for mot in MOTS_AGRICOLES):
        return False

    return True  # question valide → on peut continuer le traitement


# ============================================================
# FONCTION 2 — verifier_reponse()
# Vérifie la qualité de la réponse générée par Ollama
# AVANT de l'envoyer à l'utilisateur
# Applique 4 critères de validation successifs
# ============================================================
def verifier_reponse(reponse: str) -> str:

    # Critère 1 — réponse vide
    if not reponse or len(reponse.strip()) == 0:
        return "Je n'ai pas pu générer une réponse. Veuillez reformuler votre question."

    # Critère 2 — limiter à 4 phrases maximum pour rester concis
    phrases = [p.strip() for p in reponse.split('.') if p.strip()]
    if len(phrases) > 4:
        reponse = '. '.join(phrases[:4]) + '.'

    # Critère 3 — détecter une réponse générée en anglais
    # Si 3 mots anglais ou plus sont détectés → réponse invalide
    mots_anglais = ['the', 'is', 'are', 'you', 'this', 'that', 'with', 'for', 'and']
    if sum(1 for mot in mots_anglais if mot in reponse.lower().split()) >= 3:
        return "Je n'ai pas pu générer une réponse en français. Veuillez réessayer."

    # Critère 4 — vérifier que la réponse parle bien d'agriculture
    # Si aucun mot agricole n'est dans la réponse → réponse hors sujet
    if not any(mot in reponse.lower() for mot in MOTS_AGRICOLES):
        return "Je suis spécialisé uniquement en agriculture tunisienne. Posez-moi une question agricole."

    # Tous les critères sont validés → réponse envoyée à l'utilisateur
    return reponse.strip()


# ============================================================
# CLASSE RagEngine — Moteur principal du chatbot
# Contient toute la logique RAG :
# Retrieval (récupération) + Generation (génération)
# ============================================================
class RagEngine:

    def __init__(self):
        # Chargement de la configuration globale
        config = Config()
        self.config = config

        # Chargement du modèle de vectorisation SentenceTransformer
        # Ce modèle transforme le texte en vecteurs numériques
        # Il est multilingue et supporte le français
        self.modele = SentenceTransformer(config.EMBEDDING_MODEL)

        # Connexion à la base de données vectorielle ChromaDB
        # PersistentClient = les données sont sauvegardées sur le disque
        self.client = chromadb.PersistentClient(path=config.CHROMA_PATH)

        # Accès à la collection qui contient les 9137 documents agricoles
        self.collection = self.client.get_collection(config.COLLECTION_NAME)

        # ========== AJOUT CACHE ==========
        # Dictionnaire pour stocker les réponses déjà générées
        # Clé = question, Valeur = réponse
        self.cache = {}
        # ========== FIN AJOUT CACHE ==========

        print(f"rag pret : {self.collection.count()} documents")


    # ============================================================
    # MÉTHODE chercher() — Étape RETRIEVAL du RAG
    # Transforme la question en vecteur et cherche les documents
    # les plus similaires dans ChromaDB
    # Retourne les documents dont la similarité dépasse le seuil
    # ============================================================
    def chercher(self, question):

        # Vectorisation de la question avec SentenceTransformer
        # La question texte est transformée en vecteur numérique
        vecteur = self.modele.encode([question]).tolist()

        # Recherche des TOP_K documents les plus similaires dans ChromaDB
        # ChromaDB compare le vecteur de la question avec les 9137 vecteurs stockés
        resultats = self.collection.query(
            query_embeddings=vecteur,
            n_results=self.config.TOP_K  # retourne les 5 plus similaires
        )

        docs      = resultats["documents"][0]  # textes des documents trouvés
        distances = resultats["distances"][0]  # scores de similarité

        # Filtrage — on garde uniquement les documents
        # dont la similarité dépasse le seuil SIMILARITY_THRESHOLD
        # Les documents trop éloignés sont ignorés
        docs_filtres = []
        for doc, dist in zip(docs, distances):
            if dist < self.config.SIMILARITY_THRESHOLD:
                docs_filtres.append(doc)

        return docs_filtres  # liste des documents pertinents


    # ============================================================
    # MÉTHODE generer_reponse() — Orchestrateur principal du RAG
    # Cette méthode orchestre toutes les étapes dans l'ordre :
    # 1. Validation de la question
    # 2. Recherche dans ChromaDB (Retrieval)
    # 3. Construction du prompt avec contexte (Augmented)
    # 4. Génération de la réponse avec Ollama (Generation)
    # 5. Vérification de la réponse avant envoi
    # ============================================================
    def generer_reponse(self, question: str) -> str:

        # ========== AJOUT CACHE ==========
        # Vérifier si la question est déjà dans le cache
        if question in self.cache:
            print(f"✅ Réponse du cache pour : {question}")
            return self.cache[question]
        # ========== FIN AJOUT CACHE ==========

        # ÉTAPE 1 — Validation de la question
        # Si la question ne contient aucun mot agricole → rejet immédiat
        # On n'appelle ni ChromaDB ni Ollama → économie de ressources
        if not est_question_agricole(question):
            return "Je suis spécialisé uniquement en agriculture tunisienne. Posez-moi une question sur l'irrigation, les maladies des plantes ou le rendement agricole."

        # ÉTAPE 2 — Retrieval : recherche des documents pertinents
        # ChromaDB cherche les 5 documents les plus similaires
        # dans les 9137 documents du dataset agricole tunisien
        docs = self.chercher(question)

        # ÉTAPE 3 — Vérification : aucun document trouvé
        # Si ChromaDB ne trouve aucun document suffisamment similaire
        # on retourne un message d'information sans appeler Ollama
        if not docs:
            return "Je n'ai pas suffisamment d'informations pour répondre à cette question. Consultez un agronome local."

        # ÉTAPE 4 — Augmented : construction du contexte enrichi
        # Les documents trouvés sont combinés en un seul texte de contexte
        # Ce contexte sera injecté dans le prompt pour guider Ollama
        context = "\n".join(docs)

        # ÉTAPE 5 — Construction du prompt complet
        # Le prompt combine les instructions du SYSTEM_PROMPT
        # avec le contexte trouvé et la question de l'agriculteur
        prompt = SYSTEM_PROMPT.format(
            context=context,
            question=question
        )

        # ÉTAPE 6 — Generation : génération de la réponse avec Ollama
        # Ollama exécute le modèle gemma3:4b localement sur le PC
        # sans connexion internet et sans envoyer les données à un serveur
        response = ollama.generate(
            model=self.config.OLLAMA_MODEL,
            prompt=prompt,
            options={
                "num_predict": self.config.NUM_PREDICT,  # longueur max de la réponse
                "temperature": self.config.TEMPERATURE,  # précision du modèle
                "num_ctx"    : self.config.NUM_CTX        # taille du contexte
            }
        )

        # Extraction du texte de la réponse générée
        reponse_brute = response["response"].strip()

        # ÉTAPE 7 — Vérification de la réponse avant envoi à l'utilisateur
        # La fonction verifier_reponse() applique 4 critères de qualité
        # et retourne soit la réponse validée soit un message d'erreur
        reponse_finale = verifier_reponse(reponse_brute)

        # ========== AJOUT CACHE ==========
        # Stocker la réponse dans le cache pour les prochaines fois
        self.cache[question] = reponse_finale
        # ========== FIN AJOUT CACHE ==========

        return reponse_finale  # réponse envoyée au frontend via app.py