#!/usr/bin/env python3
"""
==============================================================
  DIOULA AI — Fine-tuning QLoRA
  Compatible : trl==1.3.0 + transformers==5.7.0
  
  Mac MPS  → modèle 1B, pas de 4-bit
  AWS CUDA → modèle 8B, 4-bit quantisé

USAGE :
  python3 finetune_dioula.py --test          # 10 steps Mac
  python3 finetune_dioula.py --epochs 3      # entraînement complet Mac
  python3 finetune_dioula.py --epochs 5      # entraînement complet AWS
==============================================================
"""

import json, os, sys, argparse
import torch

# ── ARGUMENTS ────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="Data/dioula_alpaca_v3_finetune.json")
parser.add_argument("--output",  default="./dioula_llama_finetuned")
parser.add_argument("--epochs",  type=int,   default=3)
parser.add_argument("--lr",      type=float, default=2e-4)
parser.add_argument("--max_seq", type=int,   default=512)
parser.add_argument("--test",    action="store_true")
args = parser.parse_args()

# ── HARDWARE ─────────────────────────────────────────────────
print("═"*60)
print("   🌍 DIOULA AI — Fine-tuning QLoRA")
print("   trl 1.3.0 + transformers 5.7.0")
print("═"*60)

if torch.cuda.is_available():
    device        = "cuda"
    USE_4BIT      = True
    MODEL_NAME    = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    BATCH         = 4
    GRAD_ACCUM    = 1
    print(f"   Hardware : GPU {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device        = "mps"
    USE_4BIT      = False
    MODEL_NAME    = "meta-llama/Llama-3.2-1B-Instruct"
    BATCH         = 1
    GRAD_ACCUM    = 4
    print(f"   Hardware : Apple Silicon MPS")
else:
    device        = "cpu"
    USE_4BIT      = False
    MODEL_NAME    = "meta-llama/Llama-3.2-1B-Instruct"
    BATCH         = 1
    GRAD_ACCUM    = 4
    print(f"   Hardware : CPU")

print(f"   Modèle   : {MODEL_NAME}")
print(f"   4-bit    : {'OUI' if USE_4BIT else 'NON'}")
print(f"   Test     : {'OUI (10 steps)' if args.test else 'NON'}")
print("═"*60)

# ── IMPORTS ──────────────────────────────────────────────────
print("\n📦 Imports...")
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType
print("   ✅ OK")

# ── DATASET ──────────────────────────────────────────────────
print(f"\n📂 Chargement dataset...")
if not os.path.exists(args.dataset):
    print(f"   ❌ Introuvable : {args.dataset}")
    sys.exit(1)

with open(args.dataset, encoding="utf-8") as f:
    raw = json.load(f)
print(f"   ✅ {len(raw)} paires")

TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Tu es un expert en langue Dioula (Julakan) de Côte d'Ivoire.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{instruction}{input}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
{output}<|eot_id|>"""

def fmt(ex):
    inp = f"\n{ex.get('input','').strip()}" if ex.get("input","").strip() and ex.get("input","").strip() != "(aucun)" else ""
    return {"text": TEMPLATE.format(
        instruction=ex.get("instruction","").strip(),
        input=inp,
        output=ex.get("output","").strip()
    )}

formatted = [fmt(ex) for ex in raw]
ds        = Dataset.from_list(formatted).train_test_split(test_size=0.1, seed=42)
train_ds  = ds["train"]
eval_ds   = ds["test"]
print(f"   ✅ Train: {len(train_ds)} | Eval: {len(eval_ds)}")
print(f"\n   Aperçu :\n   {formatted[0]['text'][:200].replace(chr(10), chr(10)+'   ')}")

# ── TOKENIZER ────────────────────────────────────────────────
print(f"\n🔤 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "right"
print(f"   ✅ OK")

# ── TOKENISATION ─────────────────────────────────────────────
def tokenize(ex):
    return tokenizer(
        ex["text"],
        truncation=True,
        max_length=args.max_seq,
        padding=False,
    )

print(f"\n🔠 Tokenisation...")
train_tok = train_ds.map(tokenize, batched=False, remove_columns=["text"])
eval_tok  = eval_ds.map(tokenize,  batched=False, remove_columns=["text"])

# Ajouter labels = input_ids pour le language modeling
def add_labels(ex):
    ex["labels"] = ex["input_ids"].copy()
    return ex

train_tok = train_tok.map(add_labels)
eval_tok  = eval_tok.map(add_labels)
print(f"   ✅ OK")

# ── MODÈLE ───────────────────────────────────────────────────
print(f"\n⬇️  Chargement modèle...")

if USE_4BIT:
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map={"": device},
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

print(f"   ✅ Modèle sur {device.upper()}")

# ── LoRA ─────────────────────────────────────────────────────
print(f"\n🔧 LoRA...")
lora = LoraConfig(
    r              = 8 if device != "cuda" else 16,
    lora_alpha     = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout   = 0.05,
    bias           = "none",
    task_type      = TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()
print(f"   ✅ OK")

# ── TRAINING ARGS ────────────────────────────────────────────
print(f"\n⚙️  TrainingArguments...")
training_args = TrainingArguments(
    output_dir                  = args.output,
    num_train_epochs            = args.epochs,
    per_device_train_batch_size = BATCH,
    per_device_eval_batch_size  = 1,
    gradient_accumulation_steps = GRAD_ACCUM,
    learning_rate               = args.lr,
    lr_scheduler_type           = "cosine",
    warmup_steps                = 10,
    fp16                        = USE_4BIT,
    bf16                        = False,
    logging_steps               = 1,
    eval_strategy               = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    max_steps                   = 10 if args.test else -1,
    optim                       = "adamw_torch",
    weight_decay                = 0.01,
    report_to                   = "none",
    save_total_limit            = 2,
    dataloader_pin_memory       = False,
)
print(f"   ✅ OK")

# ── TRAINER ──────────────────────────────────────────────────
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model         = model,
    args          = training_args,
    train_dataset = train_tok,
    eval_dataset  = eval_tok,
    data_collator = collator,
)

# ── ENTRAÎNEMENT ─────────────────────────────────────────────
steps = "10 (test)" if args.test else f"~{len(train_ds)*args.epochs // max(BATCH*GRAD_ACCUM,1)}"
print(f"\n🚀 Entraînement — {steps} steps")
print("─"*60)

trainer.train()

# ── SAUVEGARDE ───────────────────────────────────────────────
print(f"\n💾 Sauvegarde → {args.output}")
os.makedirs(args.output, exist_ok=True)
model.save_pretrained(args.output)
tokenizer.save_pretrained(args.output)
print(f"   ✅ Sauvegardé !")

# ── TEST POST-TRAINING ───────────────────────────────────────
print(f"\n🧪 Test post-training...")
model.eval()

prompt = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Tu es un expert en langue Dioula (Julakan) de Côte d'Ivoire.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Traduis en dioula : Bonjour, comment vas-tu ?<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

inputs = tokenizer(prompt, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens = 60,
        temperature    = 0.3,
        do_sample      = True,
        pad_token_id   = tokenizer.eos_token_id,
    )

response = tokenizer.decode(out[0], skip_special_tokens=True)
answer   = response.split("assistant")[-1].strip()
print(f"\n   Q : Bonjour, comment vas-tu ?")
print(f"   R : {answer}")

print(f"""
🎉 Terminé !
   Modèle : {args.output}
   
   Prochaines étapes :
   → Sur AWS : python3 finetune_dioula.py --epochs 5
   → API     : uvicorn api.main:app --port 8000
""")