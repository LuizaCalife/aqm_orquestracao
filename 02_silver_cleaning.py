# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Higienização, Qualidade (ISO/IEC 5259-2) e Quarentena na Camada Silver
# MAGIC
# MAGIC **O que faz este arquivo:** lê a tabela Bronze do perfil configurado e executa as quatro
# MAGIC etapas de qualidade da camada Silver:
# MAGIC 1. Conversão de data/hora para formato padronizado (`event_timestamp`);
# MAGIC 2. Categorização operacional (faixas HTTP 2xx/3xx/4xx/5xx ou severidade de log);
# MAGIC 3. Preenchimento de campos opcionais ausentes com `'N/A'`;
# MAGIC 4. Remoção determinística de duplicatas por função de janela (`Window.partitionBy`) e
# MAGIC    isolamento de registros malformados ou com data inválida em tabela Delta de quarentena.
# MAGIC
# MAGIC **Relação com o artigo:** implementa o **OE2**, a **Seção 4.2 (Limpeza Silver e Medidas de
# MAGIC Qualidade ISO/IEC 5259)**, o **Quadro 4** e produz a reconciliação contábil exata da
# MAGIC **Seção 4.3 (Tabela 1)**.

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import time

try:
    spark
except NameError:
    from delta import configure_spark_with_delta_pip
    builder = (
        SparkSession.builder.appName("silver-cleaning")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()

# COMMAND ----------

LOG_PROFILES = {
    "apache_combined": {
        "timestamp_format": "dd/MMM/yyyy:HH:mm:ss Z",
        "category_type": "http_status",
        "category_source_field": "status_raw",
        "key_columns": ["ip", "timestamp_raw", "method", "endpoint", "status_raw"],
        "nullable_id_columns": ["referer", "user_agent"],
    },
    "json_app_log": {
        "timestamp_format": "yyyy-MM-dd'T'HH:mm:ss",
        "category_type": "severity_level",
        "category_source_field": "severity",
        "key_columns": ["log_id"],
        "nullable_id_columns": ["host", "service"],
    },
    "hdfs_text": {
        "timestamp_format": "yyMMdd HHmmss",
        "category_type": "severity_level",
        "category_source_field": "severity",
        "key_columns": ["timestamp_raw", "pid", "message"],
        "nullable_id_columns": ["component"],
    },
}

SEVERITY_MAP = {
    "ERR": "ERROR", "ERROR": "ERROR", "FATAL": "CRITICAL", "CRIT": "CRITICAL",
    "CRITICAL": "CRITICAL", "WARN": "WARNING", "WARNING": "WARNING",
    "INFO": "INFO", "DEBUG": "DEBUG",
}

CATALOG_NAME = "workspace"
PROFILE_NAME = "apache_combined"
BRONZE_TABLE = f"{CATALOG_NAME}.bronze.{PROFILE_NAME}_raw"
SILVER_TABLE = f"{CATALOG_NAME}.silver.{PROFILE_NAME}_clean"
QUARANTINE_TABLE = f"{CATALOG_NAME}.silver.{PROFILE_NAME}_quarantine"

profile = LOG_PROFILES[PROFILE_NAME]

# COMMAND ----------

t0 = time.time()

df_bronze = spark.table(BRONZE_TABLE)
total_bronze = df_bronze.count()
print(f"[{PROFILE_NAME}] Registros lidos da Bronze: {total_bronze:,}")

# Separação inicial de linhas malformadas para a tabela de quarentena
df_estruturadas = df_bronze.filter("_parsed_ok")
df_quarentena_bronze = df_bronze.filter("NOT _parsed_ok").withColumn(
    "_rejection_reason", F.lit("falha na leitura sintática da linha bruta (Bronze)")
)

# COMMAND ----------

# 1. Padronização de data e hora (Consistência de Formato)
df_tipado = df_estruturadas.withColumn(
    "event_timestamp", F.to_timestamp(F.col("timestamp_raw"), profile["timestamp_format"])
)
falhas_timestamp = df_tipado.filter(F.col("event_timestamp").isNull()).count()
print(f"Registros com data/hora não interpretável: {falhas_timestamp:,}")

# COMMAND ----------

# 2. Categorização operacional conforme o tipo de log do perfil
if profile["category_type"] == "http_status":
    status_int = F.col(profile["category_source_field"]).cast("int")
    df_categorizado = df_tipado.withColumn(
        "category",
        F.when(status_int.between(200, 299), "2xx_sucesso")
         .when(status_int.between(300, 399), "3xx_redirecionamento")
         .when(status_int.between(400, 499), "4xx_erro_cliente")
         .when(status_int.between(500, 599), "5xx_erro_servidor")
         .otherwise("desconhecido"),
    )
elif profile["category_type"] == "severity_level":
    mapping_expr = F.create_map([F.lit(x) for pair in SEVERITY_MAP.items() for x in pair])
    campo = profile["category_source_field"]
    df_categorizado = df_tipado.withColumn(
        "category",
        F.coalesce(mapping_expr[F.upper(F.col(campo))], F.upper(F.col(campo))),
    )
else:
    raise ValueError(f"category_type não suportado: {profile['category_type']}")

# COMMAND ----------

# 3. Tratamento de campos opcionais nulos (Completude)
df_filled = df_categorizado.fillna("N/A", subset=profile["nullable_id_columns"])

# COMMAND ----------

# 4. Remoção determinística de duplicatas por função de janela (Unicidade)
antes_dedup = df_filled.count()

window_key = Window.partitionBy(*profile["key_columns"]).orderBy(F.col("_ingestion_timestamp").desc())
df_dedup = (
    df_filled
    .withColumn("_rn", F.row_number().over(window_key))
    .filter(F.col("_rn") == 1)
    .drop("_rn")
)

depois_dedup = df_dedup.count()
duplicatas_removidas = antes_dedup - depois_dedup
print(f"Duplicatas removidas: {duplicatas_removidas:,} ({duplicatas_removidas / antes_dedup:.2%})")

# COMMAND ----------

# 5. Separação entre registros válidos (Silver) e inválidos (Quarentena)
df_valid = df_dedup.filter(F.col("event_timestamp").isNotNull())
df_quarentena_silver = (
    df_dedup.filter(F.col("event_timestamp").isNull())
    .withColumn("_rejection_reason", F.lit("data/hora não interpretável (Silver)"))
)

n_valid = df_valid.count()
n_quarentena_silver = df_quarentena_silver.count()
print(f"Registros válidos: {n_valid:,} | Novos em quarentena: {n_quarentena_silver:,}")

# COMMAND ----------

# 6. Escrita transacional das tabelas Delta da camada Silver e Quarentena
(
    df_valid.write.format("delta").mode("append").option("mergeSchema", "true")
    .saveAsTable(SILVER_TABLE)
)

df_quarentena_total = df_quarentena_bronze.unionByName(df_quarentena_silver, allowMissingColumns=True)
n_quarentena_total = df_quarentena_total.count()

(
    df_quarentena_total.write.format("delta").mode("append").option("mergeSchema", "true")
    .saveAsTable(QUARANTINE_TABLE)
)

tempo_total = time.time() - t0
print(f"[{PROFILE_NAME}] Etapa Silver concluída em {tempo_total:.1f} segundos.")

# COMMAND ----------

# Resumo de reconciliação contábil (Tabela 1 do artigo)
print("=" * 65)
print(f"RESUMO ({PROFILE_NAME}) - SEÇÃO 4.3 DO ARTIGO")
print("=" * 65)
print(f"Volume ingerido na camada Bronze:              {total_bronze:,} registros")
print(f"Duplicatas removidas na camada Silver:         {duplicatas_removidas:,} "
      f"({duplicatas_removidas / antes_dedup:.2%})")
print(f"Registros direcionados à quarentena (total):   {n_quarentena_total:,} "
      f"({n_quarentena_total / total_bronze:.4%})")
print(f"Tempo de processamento da camada Silver:       {tempo_total:.1f} s")
print("=" * 65)
