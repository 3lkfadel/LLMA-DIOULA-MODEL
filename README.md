# DIOULA AI — Fine-tuning LLM pour la langue Dioula

Modèle LLaMA 3.1 8B fine-tuné sur le Dioula de Côte d'Ivoire (Julakan).
Traduction français ↔ dioula, grammaire, assistance linguistique.

---

## Structure du projet

```
LLMA DIOULA MODEL/
├── finetune_dioula.py              — Fine-tuning QLoRA (Mac/AWS)
├── test_dioula.py                  — Tests automatiques + chat interactif
├── requirements.txt                — Dépendances Python
├── deploy.sh                       — Script de déploiement AWS automatique
├── .env.example                    — Template de configuration
├── Data/
│   ├── dioula_dataset_v3_final.json      — Dataset complet (24 règles + 210 mots + 169 paires)
│   ├── dioula_alpaca_v3_finetune.json    — Format Alpaca pour fine-tuning
│   └── ...
├── api/
│   └── main.py                     — API FastAPI pour servir le modèle
├── models/                         — Modèle fine-tuné (ignoré par git)
├── notebooks/                      — Expérimentations Jupyter
└── logs/                           — Logs d'entraînement (ignoré par git)
```

---

## Déploiement AWS (GPU)

### 1. Lancer une instance

Recommandé : `g4dn.xlarge` (T4 16GB, ~0.50$/h) ou `g5.xlarge` (A10G 24GB, ~1.00$/h)
AMI : **Ubuntu 22.04** ou **AWS Deep Learning AMI**

### 2. Déploiement automatique

```bash
# Sur l'instance AWS (après connexion SSH)
curl -O https://raw.githubusercontent.com/TON_USERNAME/llma-dioula-model/main/deploy.sh
bash deploy.sh
```

### 3. Configuration

```bash
nano .env          # Ajouter HF_TOKEN et ajuster les paramètres
```

### 4. Fine-tuning

```bash
source env/bin/activate
python finetune_dioula.py --epochs 5
```

### 5. Ajouter un nouveau dataset (après le 1er entraînement)

```bash
# Copier le nouveau fichier dans Data/
scp nouveau_dataset.json ubuntu@INSTANCE_IP:~/llma-dioula-model/Data/

# Réentraîner depuis le modèle de base (meilleure qualité)
python finetune_dioula.py --dataset Data/nouveau_dataset.json --epochs 3

# OU continuer depuis le checkpoint existant (plus rapide)
python finetune_dioula.py --dataset Data/nouveau_dataset.json --resume models/dioula_llama_finetuned
```

### 6. Lancer l'API

```bash
cd api/
uvicorn main:app --host 0.0.0.0 --port 8000

# Test rapide
curl http://localhost:8000/health
curl -X POST http://localhost:8000/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Bonjour, comment vas-tu ?", "direction": "fr_to_dioula"}'
```

---

## ⚡ ÉTAPE 1 — Test du modèle de base (Mac 16GB)

### Installation
```bash
pip install ollama
ollama pull llama3.1:8b
```

### Lancement
```bash
# Copie dioula_dataset_v3_final.json dans le même dossier
python3 test_dioula.py
```

Ce script :
- Injecte tout le dataset dans le system prompt
- Lance 10 tests automatiques pour évaluer le modèle de base
- Ouvre un chat interactif pour tester manuellement

**Résultat attendu sur modèle de base :** score faible (20-40%)
C'est normal ! Le modèle ne connaît pas le dioula sans fine-tuning.

---

## 🏋️ ÉTAPE 2 — Fine-tuning QLoRA (Mac ou AWS)

### Installation
```bash
pip install unsloth datasets transformers trl peft torch
```

### Sur Mac (test rapide)
```bash
python3 finetune_dioula.py --test --epochs 1 --batch 1
```

### Sur AWS (entraînement complet)
```bash
# Instance recommandée : g4dn.xlarge (16GB VRAM, ~0.50$/h)
# ou g5.xlarge (24GB VRAM, ~1$/h) pour aller plus vite

python3 finetune_dioula.py \
  --dataset data/dioula_alpaca_v3_finetune.json \
  --output  ./dioula_llama_v1 \
  --epochs  5 \
  --batch   4 \
  --lr      2e-4
```

**Durée estimée :**
- Mac CPU    : ~4-6h pour 3 epochs (non recommandé)
- Mac M2 MPS : ~1-2h pour 3 epochs (OK pour test)
- AWS g4dn   : ~15-30min pour 5 epochs ✅

---

## 🚀 ÉTAPE 3 — Export vers Ollama (après fine-tuning)

Une fois le fine-tuning terminé, exporte en GGUF pour l'utiliser avec Ollama :

```python
# Dans Python, après le fine-tuning :
model.save_pretrained_gguf(
    "./dioula_llama_v1/gguf",
    tokenizer,
    quantization_method="q4_k_m"   # 4-bit, bon compromis taille/qualité
)
```

Puis crée un Modelfile Ollama :
```
FROM ./dioula_llama_v1/gguf/model.gguf

SYSTEM """
Tu es un expert en langue Dioula (Julakan) de Côte d'Ivoire.
Tu traduis entre le français et le dioula, et tu expliques la grammaire.
"""

PARAMETER temperature 0.3
PARAMETER top_p 0.9
```

```bash
ollama create dioula-ai -f Modelfile
ollama run dioula-ai
```

---

## 📊 Dataset v3 — Contenu

| Section              | Quantité |
|----------------------|----------|
| Règles de grammaire  | 24       |
| Mots de vocabulaire  | 210      |
| Paires d'entraînement| 169      |

### Catégories vocabulaire
- Salutations, famille, corps humain
- Nourriture & marché
- Chiffres (0-1000)
- Couleurs, adjectifs, adverbes
- Verbes courants (24 verbes)
- Lieux & transport
- Finance & commerce (48 mots)
- Management & leadership (10 mots)
- Sport & football (25 mots)
- Nature & animaux

### Types de paires d'entraînement
- Traduction FR → Dioula
- Traduction Dioula → FR
- Dialogues complets
- Corrections grammaticales
- Exercices de complétion (SOV)
- Questions de compréhension
- Phrases complexes (conditionnel, but)

---

## 🔧 Paramètres QLoRA recommandés

| Paramètre         | Mac (test) | AWS (prod) |
|-------------------|------------|------------|
| rank (r)          | 8          | 16-32      |
| lora_alpha        | 8          | 16         |
| epochs            | 1-2        | 3-5        |
| batch_size        | 1          | 4-8        |
| learning_rate     | 2e-4       | 2e-4       |
| max_seq_length    | 512        | 1024       |
| quantization      | 4-bit      | 4-bit      |

---

## ⚠️ Notes importantes

1. **Validation** : Certains mots (sport, finance avancée) ont été générés par GPT-4o.
   Pour un usage professionnel, faire valider par un locuteur natif.

2. **Dialecte** : Ce modèle cible le Dioula de Côte d'Ivoire (≈ Bambara de Mali
   à 85%). Il peut y avoir des différences avec le Dioula du Burkina Faso.

3. **Volume de données** : 169 paires est suffisant pour un proof-of-concept.
   Pour un modèle production, viser 2000+ paires.

4. **Évaluation** : Toujours faire évaluer le modèle final par des locuteurs natifs.
   Les métriques automatiques (BLEU) sont insuffisantes pour les langues rares.

---

## 📚 Sources académiques

- Wikipedia — Dyula language (2026)
- Bambara language Wikipedia
- Peace Corps Bambara Training Manual (livelingua.com)
- An ka taa Manding Dictionary (dictionary.ankataa.com)
- Denis Creissels — A sketch of Bambara argument structure
- Omniglot — Dioula phonology (omniglot.com)
- Grokipedia — Dyula language orthography
