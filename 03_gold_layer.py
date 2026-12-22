# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Camada Gold: Agregação em Janelas de 15 Minutos e Conjunto Alpaca
# MAGIC
# MAGIC **O que faz este arquivo:** lê os 10,25 milhões de registros limpos da camada Silver HTTP e:
# MAGIC 1. Agrega o tráfego em 451 janelas temporais de 15 minutos, rotulando anomalias quando a
# MAGIC    taxa de erro (4xx + 5xx) supera o limiar de 5%;
# MAGIC 2. Executa agregação de segundo nível para identificar o endereço (`endpoint`) com maior
# MAGIC    concentração de falhas em cada janela;
# MAGIC 3. Gera a tabela `workspace.gold.instruction_dataset` no padrão Alpaca (`instruction`,
# MAGIC    `input`, `output`), tabelas agregadas auxiliares de métricas e exporta o arquivo
# MAGIC    `instruction_dataset.jsonl` para o estudo de caso de consumo.
# MAGIC
# MAGIC **Relação com o artigo:** implementa a **Seção 4.4 (Agregação Gold e Geração dos Conjuntos
# MAGIC de Instrução)** e o **Quadro 5**.

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window as W
import json

try:
    spark
except NameError:
    from delta import configure_spark_with_delta_pip
    builder = (
        SparkSession.builder.appName("gold-layer")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()

# COMMAND ----------

CATALOG_NAME = "workspace"
PROFILE_NAME = "apache_combined"
SILVER_TABLE = f"{CATALOG_NAME}.silver.{PROFILE_NAME}_clean"
GOLD_INSTRUCTIONS_TABLE = f"{CATALOG_NAME}.gold.instruction_dataset"
GOLD_METRICS_TABLE = f"{CATALOG_NAME}.gold.dashboard_metrics"

WINDOW_MINUTES = 15
ERROR_RATE_ANOMALY_THRESHOLD = 0.05

df_silver = spark.table(SILVER_TABLE)

# COMMAND ----------

# 1. Agregação de primeiro nível por janelas temporais de 15 minutos
df_janelas = (
    df_silver
    .groupBy(F.window("event_timestamp", f"{WINDOW_MINUTES} minutes"))
    .agg(
        F.count("*").alias("total_requests"),
        F.sum(F.when(F.col("category") == "4xx_erro_cliente", 1).otherwise(0)).alias("erros_4xx"),
        F.sum(F.when(F.col("category") == "5xx_erro_servidor", 1).otherwise(0)).alias("erros_5xx"),
        F.countDistinct("ip").alias("ips_unicos"),
        F.countDistinct("endpoint").alias("endpoints_unicos"),
    )
    .withColumn("janela_inicio", F.col("window.start"))
    .withColumn("janela_fim", F.col("window.end"))
    .withColumn("taxa_erro", (F.col("erros_4xx") + F.col("erros_5xx")) / F.col("total_requests"))
    .withColumn("anomalia", F.col("taxa_erro") > ERROR_RATE_ANOMALY_THRESHOLD)
    .drop("window")
    .orderBy("janela_inicio")
)

print(f"Janelas geradas: {df_janelas.count():,}")
print(f"Janelas classificadas como anomalia: {df_janelas.filter('anomalia').count():,}")
df_janelas.show(5, truncate=False)

# COMMAND ----------

# 2. Agregação de segundo nível: endereço mais afetado por janela
window_endpoint = (
    df_silver
    .groupBy(F.window("event_timestamp", f"{WINDOW_MINUTES} minutes"), "endpoint")
    .agg(
        F.count("*").alias("requests_endpoint"),
        F.sum(F.when(F.col("category").isin("4xx_erro_cliente", "5xx_erro_servidor"), 1).otherwise(0)).alias("erros_endpoint"),
    )
    .withColumn("janela_inicio", F.col("window.start"))
)

rank_window = W.partitionBy("janela_inicio").orderBy(F.desc("erros_endpoint"))

top_endpoint_por_janela = (
    window_endpoint
    .withColumn("_rank", F.row_number().over(rank_window))
    .filter("_rank = 1")
    .select("janela_inicio", F.col("endpoint").alias("endpoint_mais_afetado"), "erros_endpoint")
)

df_janelas_enriquecidas = df_janelas.join(top_endpoint_por_janela, on="janela_inicio", how="left")

# COMMAND ----------

# 3. Geração do conjunto de instrução no padrão Alpaca
def montar_output(anomalia, taxa_erro, endpoint_mais_afetado, erros_endpoint):
    if not anomalia:
        return "Nenhuma anomalia detectada nesta janela. O tráfego e a taxa de erro estão dentro do padrão esperado."
    return (
        f"Anomalia detectada: taxa de erro de {taxa_erro:.1%} nesta janela, acima do limiar de "
        f"{ERROR_RATE_ANOMALY_THRESHOLD:.0%}. O endpoint mais afetado foi '{endpoint_mais_afetado}', "
        f"com {erros_endpoint} respostas de erro. Recomenda-se investigar logs de aplicação desse "
        f"endpoint no intervalo indicado e verificar dependências externas (banco de dados, cache, APIs)."
    )

montar_output_udf = F.udf(montar_output)

df_instrucoes = (
    df_janelas_enriquecidas
    .withColumn(
        "instruction",
        F.lit("Você é um assistente de observabilidade. Analise as estatísticas de tráfego HTTP "
              "abaixo e diga se há indício de anomalia, explicando o motivo."),
    )
    .withColumn(
        "input",
        F.format_string(
            "Janela: %s a %s | Total de requisições: %d | Erros 4xx: %d | Erros 5xx: %d | "
            "Taxa de erro: %.2f%% | IPs únicos: %d | Endpoints únicos: %d",
            F.col("janela_inicio").cast("string"), F.col("janela_fim").cast("string"),
            F.col("total_requests"), F.col("erros_4xx"), F.col("erros_5xx"),
            F.col("taxa_erro") * 100, F.col("ips_unicos"), F.col("endpoints_unicos"),
        ),
    )
    .withColumn(
        "output",
        montar_output_udf("anomalia", "taxa_erro", "endpoint_mais_afetado", "erros_endpoint"),
    )
    .select("janela_inicio", "instruction", "input", "output", "anomalia")
)

df_instrucoes.write.format("delta").mode("overwrite").saveAsTable(GOLD_INSTRUCTIONS_TABLE)
print(f"Conjunto de instrução gravado: {df_instrucoes.count():,} exemplos "
      f"({df_instrucoes.filter('anomalia').count():,} rotulados como anomalia).")
df_instrucoes.show(3, truncate=80)

# COMMAND ----------

# 4. Tabelas auxiliares de métricas agregadas na camada Gold
df_status_dist = (
    df_silver.groupBy("category").count()
    .withColumn("metric_type", F.lit("status_distribution"))
)

df_top_endpoints = (
    df_silver.groupBy("endpoint").count()
    .orderBy(F.desc("count")).limit(20)
    .withColumn("metric_type", F.lit("top_endpoints"))
)

df_trafego_hora = (
    df_silver
    .groupBy(F.window("event_timestamp", "1 hour"))
    .agg(
        F.count("*").alias("count"),
        F.sum(F.when(F.col("category").isin("4xx_erro_cliente", "5xx_erro_servidor"), 1).otherwise(0)).alias("erros"),
    )
    .withColumn("hora", F.col("window.start"))
    .drop("window")
    .withColumn("metric_type", F.lit("trafego_por_hora"))
    .orderBy("hora")
)

df_status_dist.write.format("delta").mode("overwrite").saveAsTable(f"{GOLD_METRICS_TABLE}_status")
df_top_endpoints.write.format("delta").mode("overwrite").saveAsTable(f"{GOLD_METRICS_TABLE}_endpoints")
df_trafego_hora.write.format("delta").mode("overwrite").saveAsTable(f"{GOLD_METRICS_TABLE}_trafego")

print("Métricas auxiliares gravadas:")
print(f" - {GOLD_METRICS_TABLE}_status")
print(f" - {GOLD_METRICS_TABLE}_endpoints")
print(f" - {GOLD_METRICS_TABLE}_trafego")

# COMMAND ----------

# 5. Exportação do conjunto de instrução para JSONL (consumo no estudo de caso)
EXPORT_PATH = "/Volumes/workspace/gold/exports/instruction_dataset.jsonl"

pandas_instrucoes = df_instrucoes.select("instruction", "input", "output").toPandas()

with open(EXPORT_PATH, "w", encoding="utf-8") as f:
    for _, row in pandas_instrucoes.iterrows():
        f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")

print(f"{len(pandas_instrucoes):,} exemplos exportados para {EXPORT_PATH}")
