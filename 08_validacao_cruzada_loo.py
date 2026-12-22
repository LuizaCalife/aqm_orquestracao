# Databricks notebook source
# MAGIC %md
# MAGIC # 08 - Validação Cruzada em 5 Dobras (Leave-One-Out nas Anomalias)
# MAGIC
# MAGIC **O que faz este arquivo:** executa a validação cruzada deixando uma janela anômala de
# MAGIC fora por vez nas 5 dobras (`D1` a `D5`, índices `0` a `4`). Em cada dobra, isola a janela
# MAGIC anômala no conjunto de teste antes de aplicar o balanceamento 50/50 sobre as 4 anomalias
# MAGIC restantes no treino, ajusta o modelo `google/gemma-2-2b-it` via QLoRA (`seed=42`) e salva
# MAGIC perda final, tempo de treino, revocação e resposta gerada em JSON.
# MAGIC
# MAGIC **Relação com o artigo:** produz os resultados consolidados das 5 dobras de validação
# MAGIC cruzada descritos na **Seção 4.4** e na **Seção 4.5 (Tabela 3)**.
# MAGIC
# MAGIC **Como otimizar a execução em GPU:** por padrão `FOLDS_TO_RUN = [0, 1, 2, 3, 4]` executa
# MAGIC todas as dobras em sequência liberando VRAM a cada ciclo (`gc.collect()` e
# MAGIC `torch.cuda.empty_cache()`). Em ambientes com limite curto de tempo por execução, você
# MAGIC pode dividir as rodadas alterando `FOLDS_TO_RUN` (por exemplo, `[0]`, `[1, 2]` e `[3, 4]`).
# MAGIC
# MAGIC **Pré-requisito de credenciais:** defina a variável de ambiente `HF_TOKEN`.

# COMMAND ----------

# MAGIC %pip install -q -U transformers peft accelerate bitsandbytes datasets trl

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import gc
import json
import time
import random
import inspect
import torch
from huggingface_hub import login
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)

BASE_MODEL = "google/gemma-2-2b-it"
DATASET_PATH = "/Volumes/workspace/gold/exports/instruction_dataset.jsonl"
OUTPUT_JSON_PATH = "/Volumes/workspace/gold/exports/loo_results.json"
PROMPT_TEMPLATE = "### Instrução:\n{instruction}\n\n### Contexto:\n{input}\n\n### Resposta:\n{output}"

# Altere esta lista para rodar apenas um subconjunto das 5 dobras (ex.: [0], [1, 2], [3, 4])
FOLDS_TO_RUN = [0, 1, 2, 3, 4]

# COMMAND ----------

def rotulo_do_texto(texto):
    t = texto.lower()
    if "nenhuma anomalia" in t:
        return False
    if "anomalia detectada" in t:
        return True
    return None

def montar_prompt(ex):
    return f"### Instrução:\n{ex['instruction']}\n\n### Contexto:\n{ex['input']}\n\n### Resposta:\n"

ds_all = list(load_dataset("json", data_files=DATASET_PATH, split="train"))
normais = [x for x in ds_all if rotulo_do_texto(x["output"]) is False]
anomalias = [x for x in ds_all if rotulo_do_texto(x["output"]) is True]

random.seed(42)
random.shuffle(normais)
random.shuffle(anomalias)

held_out_normais = normais[:45]
treino_normais = normais[45:245]

usa_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if usa_bf16 else torch.float16
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

# COMMAND ----------

results = {}
for k in FOLDS_TO_RUN:
    anom_ho = anomalias[k]
    anom_tr = [anomalias[j] for j in range(len(anomalias)) if j != k]

    held_out = held_out_normais + [anom_ho]
    treino_rebal = list(treino_normais) + (anom_tr * 50)
    random.seed(42)
    random.shuffle(treino_rebal)

    ds_train = Dataset.from_list([{"text": PROMPT_TEMPLATE.format(**x)} for x in treino_rebal])
    ds_eval = Dataset.from_list([{"text": PROMPT_TEMPLATE.format(**x)} for x in held_out])

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_config)

    nome_do_limite = "max_length" if "max_length" in inspect.signature(SFTConfig.__init__).parameters else "max_seq_length"
    sft_config = SFTConfig(
        output_dir=f"/tmp/lora_loo_fold_{k}",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="no",
        bf16=usa_bf16,
        fp16=not usa_bf16,
        dataset_text_field="text",
        report_to="none",
        seed=42,
        **{nome_do_limite: 512},
    )
    trainer = SFTTrainer(model=model, args=sft_config, train_dataset=ds_train, eval_dataset=ds_eval)

    t0_tr = time.time()
    res_tr = trainer.train()
    dt_tr = time.time() - t0_tr
    train_runtime_metric = res_tr.metrics.get("train_runtime", dt_tr)

    model.eval()
    def gerar_resp(prompt, max_new_tokens=150):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            saida = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(saida[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    t0_ev = time.time()
    r_anom_ho = gerar_resp(montar_prompt(anom_ho))
    pred_anom_ho = rotulo_do_texto(r_anom_ho)

    in_sample_hits = 0
    for ex_a in anom_tr:
        if rotulo_do_texto(gerar_resp(montar_prompt(ex_a))) is True:
            in_sample_hits += 1

    norm_hits = 0
    if k == 0:
        for ex_n in held_out_normais:
            if rotulo_do_texto(gerar_resp(montar_prompt(ex_n))) is False:
                norm_hits += 1
    dt_ev = time.time() - t0_ev

    results[f"fold_{k}"] = {
        "fold": k,
        "janela_heldout": anom_ho["input"].split("|")[0].strip(),
        "taxa_erro_heldout": [p.strip() for p in anom_ho["input"].split("|") if "Taxa de erro" in p][0],
        "training_loss": round(res_tr.training_loss, 4),
        "train_runtime_s": round(train_runtime_metric, 2),
        "eval_runtime_s": round(dt_ev, 2),
        "detected_out_of_sample": (pred_anom_ho is True),
        "in_sample_recall_4": f"{in_sample_hits}/4",
        "norm_hits_45": norm_hits if k == 0 else "skip",
        "resposta_gerada": r_anom_ho.strip(),
        "resposta_referencia": anom_ho["output"].strip(),
    }
    print(f"Dobra {k} concluída: detected_out_of_sample={pred_anom_ho is True}, loss={round(res_tr.training_loss, 4)}")

    del trainer, model, base_model
    gc.collect()
    torch.cuda.empty_cache()

with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"Resultados salvos em {OUTPUT_JSON_PATH}")
dbutils.notebook.exit(json.dumps(results, ensure_ascii=False))
