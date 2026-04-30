#!/bin/bash
# ============================================================
# LLMA DIOULA MODEL — Script de déploiement AWS
# Usage : bash deploy.sh
# Testé sur : Ubuntu 22.04 LTS (AWS AMI Deep Learning)
# ============================================================

set -e  # Arrêter si une commande échoue

# ── Couleurs ─────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log()  { echo -e "${GREEN}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
err()  { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }
sep()  { echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; }

# ── Configuration ─────────────────────────────────────────────
GITHUB_REPO="https://github.com/TON_USERNAME/llma-dioula-model.git"  # ← MODIFIER
PROJECT_DIR="$HOME/llma-dioula-model"
PYTHON_VERSION="3.11"
VENV_DIR="$PROJECT_DIR/env"

sep
log "LLMA DIOULA MODEL — Déploiement AWS"
log "Date : $(date)"
log "Instance : $(curl -s http://169.254.169.254/latest/meta-data/instance-type 2>/dev/null || echo 'inconnue')"
sep

# ── 1. Mise à jour système ────────────────────────────────────
log "Mise à jour des paquets système..."
sudo apt-get update -qq
sudo apt-get upgrade -y -qq
sudo apt-get install -y -qq \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-pip \
    python${PYTHON_VERSION}-venv \
    python3-pip \
    git \
    curl \
    wget \
    htop \
    tmux \
    unzip \
    build-essential
log "Système mis à jour."

# ── 2. Drivers CUDA (si GPU détecté) ─────────────────────────
if command -v nvidia-smi &>/dev/null; then
    log "GPU NVIDIA détecté :"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

    # Vérifier si CUDA est déjà installé
    if ! command -v nvcc &>/dev/null; then
        warn "CUDA non trouvé — installation..."
        # Sur les AMIs Deep Learning AWS, CUDA est déjà présent
        # Sur Ubuntu vanilla, décommenter les lignes suivantes :
        # wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
        # sudo dpkg -i cuda-keyring_1.1-1_all.deb
        # sudo apt-get install -y cuda-toolkit-12-1
    else
        log "CUDA déjà installé : $(nvcc --version | grep release)"
    fi
    GPU_AVAILABLE=true
else
    warn "Aucun GPU NVIDIA détecté — mode CPU uniquement"
    GPU_AVAILABLE=false
fi

# ── 3. Clone du repo ──────────────────────────────────────────
if [ -d "$PROJECT_DIR" ]; then
    log "Dossier existant — mise à jour du repo..."
    cd "$PROJECT_DIR" && git pull
else
    log "Clonage du repo depuis GitHub..."
    git clone "$GITHUB_REPO" "$PROJECT_DIR"
fi
cd "$PROJECT_DIR"
log "Repo prêt dans : $PROJECT_DIR"

# ── 4. Environnement Python ───────────────────────────────────
log "Création de l'environnement virtuel Python ${PYTHON_VERSION}..."
python${PYTHON_VERSION} -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip -q
log "Environnement virtuel activé."

# ── 5. Installation des dépendances ──────────────────────────
log "Installation des requirements..."

# PyTorch avec support CUDA si GPU disponible
if [ "$GPU_AVAILABLE" = true ]; then
    log "Installation PyTorch avec CUDA 12.1..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 -q
else
    log "Installation PyTorch CPU..."
    pip install torch torchvision torchaudio -q
fi

# Unsloth (GPU uniquement — accélère le fine-tuning 2-5x)
if [ "$GPU_AVAILABLE" = true ]; then
    log "Installation Unsloth (optimisation GPU)..."
    pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" -q || \
        warn "Unsloth non installé — on continue sans"
fi

# Reste des dépendances
pip install -r requirements.txt -q
log "Dépendances installées."

# ── 6. Fichier .env ───────────────────────────────────────────
if [ ! -f "$PROJECT_DIR/.env" ]; then
    log "Création du fichier .env depuis .env.example..."
    cp "$PROJECT_DIR/.env.example" "$PROJECT_DIR/.env"
    warn "IMPORTANT : édite $PROJECT_DIR/.env et ajoute ton HF_TOKEN"
    warn "  nano $PROJECT_DIR/.env"
fi

# ── 7. Dossiers nécessaires ───────────────────────────────────
log "Création des dossiers..."
mkdir -p "$PROJECT_DIR/models"
mkdir -p "$PROJECT_DIR/logs"
mkdir -p "$PROJECT_DIR/Data"
log "Dossiers créés."

# ── 8. Résumé ─────────────────────────────────────────────────
sep
log "DÉPLOIEMENT TERMINÉ"
sep
echo ""
echo "  Projet     : $PROJECT_DIR"
echo "  Python     : $(python --version)"
echo "  PyTorch    : $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'non installé')"
echo "  GPU        : $GPU_AVAILABLE"
if [ "$GPU_AVAILABLE" = true ]; then
    echo "  CUDA       : $(python -c 'import torch; print(torch.version.cuda)' 2>/dev/null || echo 'N/A')"
fi
echo ""
echo "  Prochaines étapes :"
echo "    1. Éditer le .env :   nano $PROJECT_DIR/.env"
echo "    2. Lancer le fine-tuning :"
echo "       source $VENV_DIR/bin/activate"
echo "       cd $PROJECT_DIR"
echo "       python finetune_dioula.py --epochs 5"
echo ""
echo "    3. Lancer l'API (après entraînement) :"
echo "       cd $PROJECT_DIR/api"
echo "       uvicorn main:app --host 0.0.0.0 --port 8000"
echo ""
echo "    4. Ajouter un nouveau dataset et réentraîner :"
echo "       # Copier le nouveau fichier dans Data/"
echo "       python finetune_dioula.py --dataset Data/nouveau_dataset.json --epochs 3"
sep
