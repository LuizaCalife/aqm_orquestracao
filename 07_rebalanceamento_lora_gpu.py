# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - Ajuste Fino QLoRA com Balanceamento Pós-Divisão na Camada Gold (GPU NVIDIA A10G)
# MAGIC
# MAGIC **O que faz este arquivo:** aplica o protocolo anti-vazamento descrito no artigo:
# MAGIC 1. Separa primeiro o conjunto de teste estratificado (45 normais + 1 anomalia, `seed=42`),
# MAGIC    mantendo-o intacto na distribuição natural;
# MAGIC 2. Aplica sobreamostragem de 50x exclusivamente sobre as 4 anomalias do treino (200
# MAGIC    anômalas + 200 normais subamostradas = 400 amostras 50/50);
# MAGIC 3. Treina o modelo `google/gemma-2-2b-it` via QLoRA (NF4 4 bits, `bfloat16`, `r=16`,
# MAGIC    `alpha=32`, 3 épocas) e avalia acurácia, detecção de anomalias e retenção fora do domínio.
# MAGIC
# MAGIC **Relação com o artigo:** implementa o protocolo da **Seção 4.4** e gera os resultados da
# MAGIC coluna **LoRA N. Ater.** na **Seção 4.5 (Tabela 3 e Quadro 6)**.
# MAGIC
# MAGIC **Pré-requisito de credenciais:** defina a variável de ambiente `HF_TOKEN`.

# COMMAND ----------

# MAGIC %pip install -q -U transformers peft accelerate bitsandbytes datasets trl

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os, torch, json, random, re, inspect, time
from huggingface_hub import login
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)

t0_gpu = time.time()
BASE_MODEL = "google/gemma-2-2b-it"
DATASET_PATH = "/Volumes/workspace/gold/exports/instruction_dataset.jsonl"
OUTPUT_DIR = "/Volumes/workspace/gold/models/lora-observabilidade-rebalanceado"
SUMMARY_REBAL_PATH = "/Volumes/workspace/gold/exports/eval_summary_rebalanceado.json"

def rotulo_do_texto(texto):
    t = texto.lower()
    if "nenhuma anomalia" in t:
        return False
    if "anomalia detectada" in t:
        return True
    return None

ds_all = list(load_dataset("json", data_files=DATASET_PATH, split="train"))
normais = [x for x in ds_all if rotulo_do_texto(x["output"]) is False]
anomalias = [x for x in ds_all if rotulo_do_texto(x["output"]) is True]

random.seed(42)
random.shuffle(normais)
random.shuffle(anomalias)

# Separação prévia entre teste (45 normais + 1 anomalia) e treino (401 normais + 4 anomalias)
held_out = normais[:45] + anomalias[:1]
treino_normais = normais[45:]
treino_anomalias = anomalias[1:]

# Rebalanceamento 50/50 restrito ao conjunto de treino (200 normais + 200 anômalas)
treino_rebalanceado = treino_normais[:200] + (treino_anomalias * 50)
random.seed(42)
random.shuffle(treino_rebalanceado)

PROMPT_TEMPLATE = "### Instrução:\n{instruction}\n\n### Contexto:\n{input}\n\n### Resposta:\n{output}"
ds_train = Dataset.from_list([{"text": PROMPT_TEMPLATE.format(**x)} for x in treino_rebalanceado])
ds_eval = Dataset.from_list([{"text": PROMPT_TEMPLATE.format(**x)} for x in held_out])

usa_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if usa_bf16 else torch.float16
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb_config, device_map="auto")

lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)
model = get_peft_model(model, lora_config)

nome_do_limite = "max_length" if "max_length" in inspect.signature(SFTConfig.__init__).parameters else "max_seq_length"
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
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
    **{nome_do_limite: 512}
)

trainer = SFTTrainer(model=model, args=sft_config, train_dataset=ds_train, eval_dataset=ds_eval)
res_treino = trainer.train()
trainer.save_model(OUTPUT_DIR)

model.eval()
def montar_prompt(ex):
    return f"### Instrução:\n{ex['instruction']}\n\n### Contexto:\n{ex['input']}\n\n### Resposta:\n"

def gerar_resp(prompt, max_new_tokens=150):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        saida = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(saida[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

# Avaliação no conjunto de teste separado
acertos_ho, formato_ho, rec_norm_ho, rec_anom_ho = [], [], [], []
resp_anomalia_heldout = ""
for ex in held_out:
    y = rotulo_do_texto(ex["output"])
    r = gerar_resp(montar_prompt(ex))
    pred = rotulo_do_texto(r)
    formato_ho.append(1.0 if pred is not None else 0.0)
    acertos_ho.append(1.0 if pred == y else 0.0)
    if y is False:
        rec_norm_ho.append(1.0 if pred is False else 0.0)
    else:
        rec_anom_ho.append(1.0 if pred is True else 0.0)
        resp_anomalia_heldout = r.strip()

rec_anom_train = []
for ex in treino_anomalias:
    r = gerar_resp(montar_prompt(ex))
    pred = rotulo_do_texto(r)
    rec_anom_train.append(1.0 if pred is True else 0.0)

# Sondagem exploratória de retenção fora do domínio
general_benchmark = [
    {"pergunta": "Qual é a capital da França?", "palavras_chave": ["paris"]},
    {"pergunta": "Explique em uma frase o que é fotossíntese.", "palavras_chave": ["luz", "planta", "energia"]},
    {"pergunta": "Quanto é 12 multiplicado por 8?", "palavras_chave": ["96"]},
    {"pergunta": "Quem escreveu Dom Casmurro?", "palavras_chave": ["machado", "assis"]},
    {"pergunta": "Cite um gás essencial para a respiração humana.", "palavras_chave": ["oxigênio", "oxigenio"]},
]
scores_ret = []
for item in general_benchmark:
    r = gerar_resp(item["pergunta"]).lower()
    scores_ret.append(sum(1 for p in item["palavras_chave"] if p.lower() in r) / len(item["palavras_chave"]))
media_ret_rebal = sum(scores_ret) / len(scores_ret)
taxa_ret_rebal = media_ret_rebal / 0.8333333333

out_summary = {
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "usa_bf16_nativo": usa_bf16,
    "compute_dtype": str(compute_dtype),
    "treino_total_exemplos": len(treino_rebalanceado),
    "treino_normais": 200,
    "treino_anomalias_oversampled": 200,
    "training_loss_final": round(res_treino.training_loss, 4),
    "tempo_total_gpu_s": round(time.time() - t0_gpu, 1),
    "aderencia_formato_heldout": round(sum(formato_ho) / len(formato_ho), 4),
    "acuracia_global_heldout": round(sum(acertos_ho) / len(acertos_ho), 4),
    "recall_normais_heldout": round(sum(rec_norm_ho) / len(rec_norm_ho), 4),
    "recall_anomalia_heldout_out_of_sample": round(sum(rec_anom_ho) / len(rec_anom_ho), 4),
    "recall_anomalias_treino_in_sample": round(sum(rec_anom_train) / len(rec_anom_train), 4),
    "score_geral_rebalanceado": round(media_ret_rebal, 4),
    "taxa_retencao_rebalanceado": round(taxa_ret_rebal, 4),
    "indice_esquecimento_rebalanceado": round(max(0.0, 1.0 - taxa_ret_rebal), 4),
    "resposta_anomalia_heldout": resp_anomalia_heldout
}
with open(SUMMARY_REBAL_PATH, "w", encoding="utf-8") as f:
    json.dump(out_summary, f, indent=2, ensure_ascii=False)
dbutils.notebook.exit(json.dumps(out_summary, ensure_ascii=False))
