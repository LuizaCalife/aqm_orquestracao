# Databricks notebook source
# MAGIC %md
# MAGIC # Verificação de Recursos do Ambiente de Execução
# MAGIC
# MAGIC **O que faz este arquivo:** coleta a quantidade de núcleos de CPU, memória RAM total (em
# MAGIC GB) e versão do Apache Spark do nó Databricks Serverless utilizado nos experimentos.
# MAGIC
# MAGIC **Relação com o artigo:** fornece a especificação oficial do ambiente computacional
# MAGIC reportado na **Seção 3.1** e na **Seção 4.3** (4 núcleos virtuais, 15,3 GB de RAM e
# MAGIC Apache Spark 3.5).

# COMMAND ----------

import os, psutil, json

dbutils.notebook.exit(
    json.dumps(
        dict(
            cpu_count=os.cpu_count(),
            ram_gb=round(psutil.virtual_memory().total / (1024 ** 3), 1),
            spark_version=spark.version,
        )
    )
)
