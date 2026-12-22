# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Estudo de Caso: Ajuste Fino QLoRA sobre a Distribuição Natural (Desbalanceada)
# MAGIC
# MAGIC **O que faz este arquivo:** realiza o ajuste fino do modelo `google/gemma-2-2b-it` via
# MAGIC QLoRA (quantização 4-bit NF4, `r=16`, `lora_alpha=32`, 3 épocas) sobre a distribuição
# MAGIC original das 451 janelas da camada Gold (sem balanceamento de classes), salvando o
# MAGIC adaptador resultante.
# MAGIC
# MAGIC **Relação com o artigo:** corresponde ao regime **LoRA Desbalanceado** na **Seção 4.5**
# MAGIC (**Tabela 2**, **Tabela 3** e **Quadro 6**), evidenciando o subajuste da classe minoritária
# MAGIC quando não se aplica rebalanceamento pós-divisão.
# MAGIC
# MAGIC **Pré-requisito de credenciais:** defina a variável de ambiente `HF_TOKEN` com um token
# MAGIC válido do Hugging Face para acesso ao modelo Gemma-2.

# COMMAND ----------

# MAGIC %pip install -q -U transformers peft accelerate bitsandbytes trl datasets

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
from huggingface_hub import login

hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)

# COMMAND ----------

import inspect
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "google/gemma-2-2b-it"
DATASET_PATH = "/Volumes/workspace/gold/exports/instruction_dataset.jsonl"
OUTPUT_DIR = "/Volumes/workspace/gold/models/lora-observabilidade"

print("GPU disponível:", torch.cuda.is_available())

# COMMAND ----------

# 1. Carregamento e formatação do conjunto Alpaca (partição 90/10 com seed=42)
dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
dataset = dataset.train_test_split(test_size=0.1, seed=42)

PROMPT_TEMPLATE = (
    "### Instrução:\n{instruction}\n\n### Contexto:\n{input}\n\n### Resposta:\n{output}"
)

def formatar(exemplo):
    return {"text": PROMPT_TEMPLATE.format(**exemplo)}

dataset_formatado = dataset.map(formatar)
print(dataset_formatado)
print(dataset_formatado["train"][0]["text"][:500])

# COMMAND ----------

# 2. Carregamento do modelo base com quantização em 4 bits (NF4)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)

# COMMAND ----------

# 3. Configuração do adaptador LoRA nas camadas de atenção (Tabela 2 do artigo)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# COMMAND ----------

# 4. Treinamento supervisionado via SFTTrainer
nome_do_limite = "max_length" if "max_length" in inspect.signature(SFTConfig.__init__).parameters else "max_seq_length"
usa_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    bf16=usa_bf16,
    fp16=not usa_bf16,
    dataset_text_field="text",
    report_to="none",
    **{nome_do_limite: 512},
)

trainer = SFTTrainer(
    model=model,
    args=sft_config,
    train_dataset=dataset_formatado["train"],
    eval_dataset=dataset_formatado["test"],
)

resultado_treino = trainer.train()
print(resultado_treino)

# COMMAND ----------

# 5. Salvamento do adaptador LoRA e registro de perda final
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Adaptador LoRA salvo em: {OUTPUT_DIR}")
print(f"Perda final de treino: {resultado_treino.training_loss:.4f}")
print(f"Exemplos de treino: {len(dataset_formatado['train']):,} | Teste separado: {len(dataset_formatado['test']):,}")
