# Databricks notebook source
# MAGIC %md
# MAGIC # 00 - Download da Base de Logs HTTP (Kaggle)
# MAGIC
# MAGIC **O que faz este arquivo:** baixa a base pública *Web Server Access Logs* (Dabbas, 2019,
# MAGIC cerca de 3,5 GB e 10.365.152 linhas) diretamente do Kaggle para o Volume do Databricks
# MAGIC (`/Volumes/tcc_dados/default/acesslogs`), descompactando o arquivo no destino.
# MAGIC
# MAGIC **Relação com o artigo:** corresponde à aquisição do ativo empírico principal descrito na
# MAGIC **Seção 3.3 (Ativos Empíricos, Critérios de Seleção e Reprodutibilidade)** e na etapa 02
# MAGIC da **Seção 3.4**.
# MAGIC
# MAGIC **Pré-requisito de credenciais:** defina as variáveis de ambiente `KAGGLE_USERNAME` e
# MAGIC `KAGGLE_KEY` (ou utilize Databricks Secrets) antes de executar.

# COMMAND ----------

# MAGIC %pip install -q kaggle

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os

# Credenciais do Kaggle lidas via variáveis de ambiente ou ~/.kaggle/kaggle.json
# (nunca versionar chaves no repositório)
if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")):
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        raise EnvironmentError(
            "Defina KAGGLE_USERNAME e KAGGLE_KEY nas variáveis de ambiente "
            "(ou configure ~/.kaggle/kaggle.json) antes de executar este notebook."
        )

DESTINO = os.environ.get("RAW_LOGS_DIR", "/Volumes/tcc_dados/default/acesslogs")

# COMMAND ----------

# Download e extração direta no Volume do Databricks
import kaggle

kaggle.api.authenticate()
kaggle.api.dataset_download_files(
    "eliasdabbas/web-server-access-logs",
    path=DESTINO,
    unzip=True,
)

print("Download concluído. Conteúdo do volume:")
for f in dbutils.fs.ls(DESTINO):
    print(f"  {f.name}  ({f.size / 1e9:.2f} GB)")
