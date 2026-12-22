# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Avaliação Comparativa: Regra Estática, Modelo Base e LoRA Desbalanceado
# MAGIC
# MAGIC **O que faz este arquivo:** avalia e compara a regra estática de limiar (> 5%), o modelo
# MAGIC base `google/gemma-2-2b-it` (com adaptador desativado via `disable_adapter()`) e o modelo
# MAGIC ajustado do notebook `04_finetuning_lora.py` em dois eixos:
# MAGIC 1. Sondagem exploratória de retenção fora do domínio (5 questões gerais);
# MAGIC 2. Classificação estratificada no conjunto de teste separado (45 janelas normais e 1
# MAGIC    anomalia, `seed=42`) e nas 4 anomalias do treino.
# MAGIC
# MAGIC **Relação com o artigo:** gera os resultados das colunas **Regra Estát.**, **Base s/ Ex.**
# MAGIC e **LoRA Desb.** na **Seção 4.5 (Tabela 3 e Quadro 6)**.

# COMMAND ----------

# MAGIC %pip install -q -U transformers peft accelerate bitsandbytes datasets

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
from huggingface_hub import login

hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)

# COMMAND ----------

import torch, json, re, random
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset

BASE_MODEL = "google/gemma-2-2b-it"
ADAPTER_PATH = "/Volumes/workspace/gold/models/lora-observabilidade"
DATASET_PATH = "/Volumes/workspace/gold/exports/instruction_dataset.jsonl"
SUMMARY_PATH = "/Volumes/workspace/gold/exports/eval_summary.json"

bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# Carregamento do modelo base com o adaptador LoRA acoplado (disable_adapter alterna para o base)
modelo_carregado = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb_config, device_map="auto")
modelo = PeftModel.from_pretrained(modelo_carregado, ADAPTER_PATH)
modelo.eval()

# COMMAND ----------

# 1. Bateria exploratória de retenção fora do domínio (5 questões gerais)
general_benchmark = [
    {"pergunta": "Qual é a capital da França?", "palavras_chave": ["paris"]},
    {"pergunta": "Explique em uma frase o que é fotossíntese.", "palavras_chave": ["luz", "planta", "energia"]},
    {"pergunta": "Quanto é 12 multiplicado por 8?", "palavras_chave": ["96"]},
    {"pergunta": "Quem escreveu Dom Casmurro?", "palavras_chave": ["machado", "assis"]},
    {"pergunta": "Cite um gás essencial para a respiração humana.", "palavras_chave": ["oxigênio", "oxigenio"]},
]

# COMMAND ----------

# 2. Partição estratificada (405 treino / 46 teste separado, seed=42)
ds = load_dataset("json", data_files=DATASET_PATH, split="train")
todos_exemplos = list(ds)

def e_anomalia(texto):
    t = texto.lower()
    return ("anomalia detectada" in t) and ("nenhuma anomalia" not in t)

anomalias_idx = [i for i, e in enumerate(todos_exemplos) if e_anomalia(e["output"])]
normais_idx = [i for i, e in enumerate(todos_exemplos) if not e_anomalia(e["output"])]

random.seed(42)
test_anom_idx = set(random.sample(anomalias_idx, 1))
train_anom_idx = set(anomalias_idx) - test_anom_idx

test_norm_idx = set(random.sample(normais_idx, 45))
train_norm_idx = set(normais_idx) - test_norm_idx

held_out_idx = list(test_anom_idx | test_norm_idx)
treino_idx = list(train_anom_idx | train_norm_idx)

held_out = [todos_exemplos[i] for i in held_out_idx]
treino = [todos_exemplos[i] for i in treino_idx]

print("Partição estratificada concluída:")
print(f"  Treino:         {len(treino)} janelas ({len(train_anom_idx)} anomalias, {len(train_norm_idx)} normais)")
print(f"  Teste separado: {len(held_out)} janelas ({len(test_anom_idx)} anomalia, {len(test_norm_idx)} normais)")

# COMMAND ----------

# 3. Funções de inferência e pontuação
def gerar_resposta(prompt, max_new_tokens=150):
    inputs = tokenizer(prompt, return_tensors="pt").to(modelo.device)
    saida = modelo.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(saida[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def gerar_base(prompt):
    with modelo.disable_adapter():
        return gerar_resposta(prompt)

def gerar_ajustado(prompt):
    return gerar_resposta(prompt)

def montar_prompt(exemplo):
    return f"### Instrução:\n{exemplo['instruction']}\n\n### Contexto:\n{exemplo['input']}\n\n### Resposta:\n"

def pontuar_por_palavras_chave(resposta, palavras_chave):
    resposta_normalizada = resposta.lower()
    acertos = sum(1 for p in palavras_chave if p.lower() in resposta_normalizada)
    return acertos / len(palavras_chave)

def rotulo_do_texto(texto):
    t = texto.lower()
    if "nenhuma anomalia" in t:
        return False
    if "anomalia detectada" in t:
        return True
    return None

_p = montar_prompt(held_out[0])
_b, _a = gerar_base(_p), gerar_ajustado(_p)
print("BASE     :", _b[:200].replace("\n", " "))
print("AJUSTADO :", _a[:200].replace("\n", " "))
print("Respostas diferentes:", _b != _a)

# COMMAND ----------

# 4. Avaliação de retenção fora do domínio (base vs. ajustado)
scores_retencao_base, scores_retencao_ajustado = [], []

for item in general_benchmark:
    resp_base = gerar_base(item["pergunta"])
    resp_ajustado = gerar_ajustado(item["pergunta"])
    scores_retencao_base.append(pontuar_por_palavras_chave(resp_base, item["palavras_chave"]))
    scores_retencao_ajustado.append(pontuar_por_palavras_chave(resp_ajustado, item["palavras_chave"]))

media_retencao_base = sum(scores_retencao_base) / len(scores_retencao_base)
media_retencao_ajustado = sum(scores_retencao_ajustado) / len(scores_retencao_ajustado)

taxa_retencao = media_retencao_ajustado / media_retencao_base if media_retencao_base > 0 else float("nan")
indice_esquecimento_catastrofico = max(0.0, 1 - taxa_retencao)

print(f"Escore médio (base):     {media_retencao_base:.2%}")
print(f"Escore médio (ajustado): {media_retencao_ajustado:.2%}")
print(f"Retenção relativa:       {taxa_retencao:.2%}")
print(f"Queda relativa:          {indice_esquecimento_catastrofico:.2%}")

# COMMAND ----------

# 5. Avaliação no conjunto de teste separado (Regra Estática vs. Base vs. LoRA Desbalanceado)
def extrair_palavras_chave_do_output(output_esperado, n=5):
    palavras = re.findall(r"[a-zA-Zá-úÁ-Ú]{4,}", output_esperado.lower())
    return list(dict.fromkeys(palavras))[:n]

def media(xs):
    return sum(xs) / len(xs) if xs else float("nan")

def baseline_regra(exemplo):
    match = re.search(r"Taxa de erro:\s*([\d\.]+)%", exemplo["input"])
    if match:
        return float(match.group(1)) > 5.0
    return False

acerto_base, acerto_ajustado, acerto_regra = [], [], []
formato_base, formato_ajustado = [], []
kw_base, kw_ajustado = [], []

for exemplo in held_out:
    prompt = montar_prompt(exemplo)
    y = rotulo_do_texto(exemplo["output"])
    palavras_chave = extrair_palavras_chave_do_output(exemplo["output"])

    pred_regra = baseline_regra(exemplo)
    acerto_regra.append(1.0 if pred_regra == y else 0.0)

    rb = gerar_base(prompt)
    ra = gerar_ajustado(prompt)

    for resp, acertos, formato, kw in ((rb, acerto_base, formato_base, kw_base), (ra, acerto_ajustado, formato_ajustado, kw_ajustado)):
        pred = rotulo_do_texto(resp)
        acertos.append(1.0 if pred == y else 0.0)
        formato.append(1.0 if pred is not None else 0.0)
        kw.append(pontuar_por_palavras_chave(resp, palavras_chave))

acuracia_regra = media(acerto_regra)
acuracia_base = media(acerto_base)
acuracia_ajustado = media(acerto_ajustado)

held_out_anomalias = [e for e in held_out if rotulo_do_texto(e["output"]) is True]
held_out_normais = [e for e in held_out if rotulo_do_texto(e["output"]) is False]

recall_anom_heldout = media([1.0 if rotulo_do_texto(gerar_ajustado(montar_prompt(e))) is True else 0.0 for e in held_out_anomalias])
recall_norm_heldout = media([1.0 if rotulo_do_texto(gerar_ajustado(montar_prompt(e))) is False else 0.0 for e in held_out_normais])

treino_anomalias = [todos_exemplos[i] for i in train_anom_idx]
recall_anom_treino = media([1.0 if rotulo_do_texto(gerar_ajustado(montar_prompt(e))) is True else 0.0 for e in treino_anomalias])

print("=== RESULTADOS DA AVALIAÇÃO ESTRATIFICADA ===")
print(f"Regra Estática (taxa > 5%): Acurácia = {acuracia_regra:.2%}")
print(f"Modelo Base (sem LoRA):     Aderência Formato = {media(formato_base):.2%} | Acurácia = {acuracia_base:.2%}")
print(f"LoRA Desbalanceado:         Aderência Formato = {media(formato_ajustado):.2%} | Acurácia = {acuracia_ajustado:.2%}")
print(f"Detecção Anomalias (Teste): {recall_anom_heldout:.2%}")
print(f"Detecção Normais (Teste):   {recall_norm_heldout:.2%}")
print(f"Detecção Anomalias (Treino):{recall_anom_treino:.2%}")

# COMMAND ----------

# 6. Exportação do resumo em JSON
resumo = {
    "taxa_retencao_relativa": round(taxa_retencao, 4),
    "queda_relativa_retencao": round(indice_esquecimento_catastrofico, 4),
    "score_geral_base": round(media_retencao_base, 4),
    "score_geral_ajustado": round(media_retencao_ajustado, 4),
    "acuracia_regra_estatica": round(acuracia_regra, 4),
    "acuracia_base": round(acuracia_base, 4),
    "acuracia_ajustado": round(acuracia_ajustado, 4),
    "aderencia_formato_base": round(media(formato_base), 4),
    "aderencia_formato_ajustado": round(media(formato_ajustado), 4),
    "deteccao_anomalias_teste": round(recall_anom_heldout, 4),
    "deteccao_normais_teste": round(recall_norm_heldout, 4),
    "deteccao_anomalias_treino": round(recall_anom_treino, 4),
    "n_exemplos_retencao": len(general_benchmark),
    "n_exemplos_teste": len(held_out),
}

with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
    json.dump(resumo, f, ensure_ascii=False, indent=2)
print(f"Resumo exportado para {SUMMARY_PATH}")
