# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Catálogo Declarativo de Perfis de Log e Ingestão na Camada Bronze
# MAGIC
# MAGIC **O que faz este arquivo:**
# MAGIC 1. Cria os esquemas `bronze`, `silver` e `gold` e os volumes auxiliares no catálogo `workspace`;
# MAGIC 2. Define o catálogo declarativo `LOG_PROFILES`, separando expressões regulares, campos
# MAGIC    obrigatórios, formatos de data/hora e chaves de unicidade do motor Spark;
# MAGIC 3. Lê os arquivos brutos, extrai os campos iniciais, marca linhas válidas (`_parsed_ok`),
# MAGIC    anexa metadados de linhagem (`_source_file`, `_ingestion_timestamp`) e grava na tabela
# MAGIC    Delta da camada Bronze em modo somente inserção (`append`).
# MAGIC
# MAGIC **Relação com o artigo:** implementa o **OE1**, a **Seção 4.1 (Ingestão Bronze e Catálogo de
# MAGIC Perfis de Log)**, o **Quadro 3** (`LOG_PROFILES`) e gera as métricas da etapa Bronze na
# MAGIC **Seção 4.3 (Tabela 1)**.

# COMMAND ----------

CATALOG_NAME = "workspace"

spark.sql(f"USE CATALOG {CATALOG_NAME}")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.bronze")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.silver")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG_NAME}.gold")

spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG_NAME}.gold.exports")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG_NAME}.gold.models")

print(f"Schemas bronze, silver e gold e volumes auxiliares prontos em {CATALOG_NAME}.")

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

try:
    spark
except NameError:
    from delta import configure_spark_with_delta_pip
    builder = (
        SparkSession.builder.appName("bronze-ingestion")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()

# COMMAND ----------

# Catálogo declarativo de perfis de log (Quadro 3 do artigo)
LOG_PROFILES = {
    "apache_combined": {
        "read_format": "text",
        "pattern": (
            r'^(\S+) \S+ \S+ \[(.*?)\] '
            r'"(\S+) (\S+)[^"]*" (\d{3})(?: (\S+))?'
            r'(?: "([^"]*)" "([^"]*)")?'
        ),
        "field_groups": {
            "ip": 1, "timestamp_raw": 2, "method": 3, "endpoint": 4,
            "status_raw": 5, "size_raw": 6, "referer": 7, "user_agent": 8,
        },
        "required_fields": ["ip", "timestamp_raw", "method", "endpoint", "status_raw"],
        "timestamp_format": "dd/MMM/yyyy:HH:mm:ss Z",
        "category_type": "http_status",
        "category_source_field": "status_raw",
        "key_columns": ["ip", "timestamp_raw", "method", "endpoint", "status_raw"],
        "nullable_id_columns": ["referer", "user_agent"],
    },
    "json_app_log": {
        "read_format": "json",
        "field_map": {
            "id": "log_id", "ts": "timestamp_raw", "level": "severity",
            "msg": "message", "hostname": "host", "service": "service",
        },
        "required_fields": ["timestamp_raw", "message"],
        "timestamp_format": "yyyy-MM-dd'T'HH:mm:ss",
        "category_type": "severity_level",
        "category_source_field": "severity",
        "key_columns": ["log_id"],
        "nullable_id_columns": ["host", "service"],
    },
    "hdfs_text": {
        "read_format": "text",
        "pattern": r'^(\d{6} \d{6}) (\d+) (\w+) ([^:]+): (.*)$',
        "field_groups": {
            "timestamp_raw": 1, "pid": 2, "severity": 3, "component": 4, "message": 5,
        },
        "required_fields": ["timestamp_raw", "message"],
        "timestamp_format": "yyMMdd HHmmss",
        "category_type": "severity_level",
        "category_source_field": "severity",
        "key_columns": ["timestamp_raw", "pid", "message"],
        "nullable_id_columns": ["component"],
    },
}

# Perfil ativo desta execução ("apache_combined" para HTTP ou "hdfs_text" para HDFS)
PROFILE_NAME = "apache_combined"
SOURCE_PATH = "/Volumes/tcc_dados/default/acesslogs/access.log"
BRONZE_TABLE = f"{CATALOG_NAME}.bronze.{PROFILE_NAME}_raw"

profile = LOG_PROFILES[PROFILE_NAME]

# COMMAND ----------

def ingerir_texto_com_regex(caminho, profile):
    df_raw = spark.read.text(caminho).withColumnRenamed("value", "_raw_line")

    def extract(group_idx):
        valor = F.regexp_extract(F.col("_raw_line"), profile["pattern"], group_idx)
        return F.when(valor == "", None).otherwise(valor)

    df = df_raw
    for campo, idx in profile["field_groups"].items():
        df = df.withColumn(campo, extract(idx))
    return df


def ingerir_json(caminho, profile):
    df_raw = spark.read.json(caminho)
    df = df_raw
    for campo_origem, campo_canonico in profile["field_map"].items():
        if campo_origem in df.columns:
            df = df.withColumnRenamed(campo_origem, campo_canonico)
    return df


if profile["read_format"] == "text":
    df_ingerido = ingerir_texto_com_regex(SOURCE_PATH, profile)
elif profile["read_format"] == "json":
    df_ingerido = ingerir_json(SOURCE_PATH, profile)
else:
    raise ValueError(f"read_format não suportado: {profile['read_format']}")

# Verificação dos campos obrigatórios definidos no perfil
condicao_ok = F.lit(True)
for campo in profile["required_fields"]:
    condicao_ok = condicao_ok & F.col(campo).isNotNull() if campo in df_ingerido.columns else F.lit(False)

df_bronze = (
    df_ingerido
    .withColumn("_parsed_ok", condicao_ok)
    .withColumn("_log_profile", F.lit(PROFILE_NAME))
    .withColumn("_source_file", F.col("_metadata.file_path"))
    .withColumn("_ingestion_timestamp", F.current_timestamp())
)

total_lidas = df_bronze.count()
total_parseadas = df_bronze.filter("_parsed_ok").count()
print(f"[{PROFILE_NAME}] Linhas lidas: {total_lidas:,} | Válidas: {total_parseadas:,} | "
      f"Malformadas: {total_lidas - total_parseadas:,}")

# COMMAND ----------

# Escrita imutável em modo somente inserção (Delta Lake)
(
    df_bronze.write
    .format("delta")
    .mode("append")
    .option("mergeSchema", "true")
    .saveAsTable(BRONZE_TABLE)
)

print(f"{total_lidas:,} registros gravados em '{BRONZE_TABLE}' (perfil: {PROFILE_NAME}).")

# COMMAND ----------

# Métricas consolidadas da etapa Bronze (Tabela 1 do artigo)
print(f"=== Métricas Bronze ({PROFILE_NAME}) ===")
print(f"Volume ingerido: {total_lidas:,} registros")
print(f"Malformados (candidatos à quarentena): {total_lidas - total_parseadas:,} "
      f"({(total_lidas - total_parseadas) / total_lidas:.4%})")
