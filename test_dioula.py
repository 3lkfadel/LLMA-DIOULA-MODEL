#!/usr/bin/env python3
"""
==============================================================
  DIOULA AI — Script de test interactif
  Modèle : LLaMA 3.1 8B via Ollama
  Usage  : python3 test_dioula.py
==============================================================
"""

import json
import os
import sys

try:
    import ollama
except ImportError:
    print("❌ ollama non installé. Lance : pip install ollama")
    sys.exit(1)

# ── CONFIG ──────────────────────────────────────────────────
MODEL       = "llama3.1:8b"
DATASET_PATH = "Data/dioula_dataset_v3_final.json"   # même dossier que ce script
# ────────────────────────────────────────────────────────────


def load_dataset(path: str) -> dict:
    """Charge le dataset JSON depuis le disque."""
    if not os.path.exists(path):
        print(f"❌ Dataset introuvable : {path}")
        print("   Place dioula_dataset_v3_final.json dans le même dossier que ce script.")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_system_prompt(dataset: dict) -> str:
    """Construit le system prompt à partir du dataset."""

    # ── Règles de grammaire (résumé court)
    gramm_lines = []
    for g in dataset.get("grammaire", [])[:12]:   # 12 règles académiques suffisent
        ex = g.get("exemple_dioula", "")
        fr = g.get("exemple_français", "") or g.get("exemple_français", "")
        gramm_lines.append(f"- {g['regle']} : {ex} = {fr}")

    # ── Vocabulaire (format compact)
    vocab_lines = []
    for v in dataset.get("vocabulaire", []):
        fr  = v.get("français", "")
        dyu = v.get("dioula", "")
        if fr and dyu:
            vocab_lines.append(f"{fr} → {dyu}")

    # ── Exemples de paires (30 variés)
    paires = dataset.get("paires_entrainement", [])
    exemples = []
    for p in paires[:30]:
        instr = p.get("instruction", "")
        inp   = p.get("input", "")
        out   = p.get("output", "")
        if inp:
            exemples.append(f"Q: {instr} — {inp}\nR: {out}")
        else:
            exemples.append(f"Q: {instr}\nR: {out}")

    system = f"""Tu es un expert linguiste en Dioula (Julakan), la langue commerciale de Côte d'Ivoire.
Tu traduis entre le français et le dioula, tu expliques la grammaire, et tu réponds en dioula quand on te le demande.

══ RÈGLES GRAMMATICALES ESSENTIELLES ══
{chr(10).join(gramm_lines)}

Règles clés à retenir :
• Ordre SOV : Sujet + [Auxiliaire] + Objet + Verbe  (≠ français SVO)
• Présent affirmatif : bɛ    → Ne bɛ dumu = Je mange
• Présent négatif   : tɛ    → Ne tɛ dumu = Je ne mange pas  
• Passé             : ye    → Ne ye dumu  = J'ai mangé
• Futur             : bɛna  → Ne bɛna dumu = Je vais manger
• Possession        : ka    → ne ka so = ma maison
• Pluriel           : -w    → denw = les enfants
• Pas de genre grammatical (il/elle = a)

══ VOCABULAIRE DE BASE ══
{chr(10).join(vocab_lines[:80])}

══ EXEMPLES D'ÉCHANGES ══
{chr(10).join(exemples)}

══ INSTRUCTIONS ══
- Réponds toujours de façon précise et concise
- Pour les traductions, donne la phrase dioula + une glose mot à mot entre crochets si utile
- Si une phrase est complexe, explique la structure
- Tu peux mélanger français et dioula pour expliquer
- Pour les questions de grammaire, donne toujours un exemple
"""
    return system


def run_test_auto(client, system_prompt: str):
    """Lance une série de tests automatiques pour évaluer le modèle."""
    tests = [
        ("Baseline — salutation",   "Traduis en dioula : Bonjour, comment vas-tu ?"),
        ("Baseline — réponse",      "Traduis en dioula : Je vais bien, merci beaucoup."),
        ("Grammaire — passé",       "Traduis en dioula : Ma mère a acheté du riz hier."),
        ("Grammaire — futur",       "Traduis en dioula : Nous irons à Abidjan demain."),
        ("Grammaire — négation",    "Traduis en dioula : Il ne sait pas parler dioula."),
        ("Grammaire — question",    "Traduis en dioula : Où est le marché ?"),
        ("Vocabulaire — finance",   "Traduis en dioula : Mon entreprise fait des bénéfices."),
        ("Vocabulaire — sport",     "Traduis en dioula : Notre équipe a gagné le tournoi."),
        ("Compréhension inverse",   "Traduis en français : Ne bɛ julakan kalan kosɛbɛ."),
        ("Explication grammaire",   "Explique la différence entre bɛ et tɛ en dioula."),
    ]

    print("\n" + "═"*60)
    print("   🧪 TESTS AUTOMATIQUES")
    print("═"*60)

    scores = []
    for cat, question in tests:
        print(f"\n[{cat}]")
        print(f"❓ {question}")
        print("💬 ", end="", flush=True)

        response = client.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": question}
            ]
        )
        answer = response["message"]["content"]
        print(answer)

        # Auto-évaluation simple
        ok = input("\n   ✅ Réponse correcte ? (o/n/s pour skip) : ").strip().lower()
        if ok == "o":
            scores.append(1)
        elif ok == "n":
            scores.append(0)

    if scores:
        score = sum(scores) / len(scores) * 100
        print(f"\n══ SCORE BASELINE : {score:.0f}% ({sum(scores)}/{len(scores)}) ══")
        if score >= 70:
            print("🟢 Bon niveau de base — le fine-tuning va vraiment l'améliorer !")
        elif score >= 40:
            print("🟡 Niveau moyen — le fine-tuning est indispensable.")
        else:
            print("🔴 Niveau faible — le modèle de base ne connaît pas le dioula.")
            print("   C'est normal et attendu ! Le fine-tuning va tout changer.")


def run_chat_interactif(client, system_prompt: str):
    """Mode chat interactif avec historique de conversation."""
    print("\n" + "═"*60)
    print("   💬 MODE CHAT INTERACTIF")
    print("   Tape 'quitter' pour arrêter | 'reset' pour nouvelle conv")
    print("═"*60)

    history = []

    while True:
        user_input = input("\n🧑 Toi : ").strip()

        if not user_input:
            continue
        if user_input.lower() in ["quitter", "quit", "exit", "q"]:
            print("\n👋 A bientôt ! I ni baaraka !")
            break
        if user_input.lower() == "reset":
            history = []
            print("🔄 Conversation réinitialisée.")
            continue

        history.append({"role": "user", "content": user_input})

        messages = [{"role": "system", "content": system_prompt}] + history

        print("🤖 Dioula AI : ", end="", flush=True)

        # Streaming de la réponse
        full_response = ""
        stream = client.chat(model=MODEL, messages=messages, stream=True)
        for chunk in stream:
            token = chunk["message"]["content"]
            print(token, end="", flush=True)
            full_response += token

        print()  # saut de ligne
        history.append({"role": "assistant", "content": full_response})


def main():
    print("═"*60)
    print("   🌍 DIOULA AI — Test du modèle de base")
    print(f"   Modèle : {MODEL}")
    print(f"   Dataset : {DATASET_PATH}")
    print("═"*60)

    # Charger dataset
    print("\n📂 Chargement du dataset...")
    dataset = load_dataset(DATASET_PATH)
    meta = dataset.get("meta", {})
    stats = meta.get("stats", {})
    print(f"   ✅ {stats.get('total_vocabulaire', '?')} mots")
    print(f"   ✅ {stats.get('total_paires_entrainement', '?')} paires d'entraînement")
    print(f"   ✅ {stats.get('total_regles_grammaire', '?')} règles de grammaire")

    # Construire system prompt
    print("\n🔧 Construction du system prompt...")
    system_prompt = build_system_prompt(dataset)
    print(f"   ✅ System prompt : {len(system_prompt)} caractères")

    # Vérifier Ollama
    print(f"\n🔌 Connexion à Ollama ({MODEL})...")
    try:
        client = ollama
        # Test ping
        client.chat(
            model=MODEL,
            messages=[{"role": "user", "content": "test"}],
        )
        print("   ✅ Ollama connecté !")
    except Exception as e:
        print(f"   ❌ Erreur Ollama : {e}")
        print(f"   Vérifie que Ollama tourne (ollama serve) et que {MODEL} est pulled.")
        sys.exit(1)

    # Menu
    print("\n" + "═"*60)
    print("   QUE VEUX-TU FAIRE ?")
    print("   1 — Tests automatiques (évalue le modèle de base)")
    print("   2 — Chat interactif")
    print("   3 — Les deux")
    print("═"*60)
    choix = input("   Ton choix (1/2/3) : ").strip()

    if choix == "1":
        run_test_auto(client, system_prompt)
    elif choix == "2":
        run_chat_interactif(client, system_prompt)
    elif choix == "3":
        run_test_auto(client, system_prompt)
        run_chat_interactif(client, system_prompt)
    else:
        print("Choix invalide. Lancement du chat par défaut.")
        run_chat_interactif(client, system_prompt)


if __name__ == "__main__":
    main()
