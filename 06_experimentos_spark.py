# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Experimentos de Engenharia de Dados em Apache Spark
# MAGIC
# MAGIC **O que faz este arquivo:** consolida em um único notebook todos os ensaios empíricos
# MAGIC de engenharia de dados executados sobre o cluster Databricks Serverless (4 vCPUs,
# MAGIC 15,3 GB RAM, Photon):
# MAGIC - **Experimento A (HDFS):** validação de extensibilidade do catálogo `LOG_PROFILES` com
# MAGIC   a base complementar `HDFS_2k.log` (Loghub) nas camadas Bronze e Silver;
# MAGIC - **Experimento B (Estabilidade de 1 s):** verificação de estabilidade das 451 janelas
# MAGIC   e 5 anomalias antes e após a remoção determinística de duplicatas na base HTTP;
# MAGIC - **Experimento C (Escalabilidade 1M e 5M):** medição isolada de tempo, vazão, linhas
# MAGIC   malformadas e duplicatas da camada Silver em subamostras limpas de 1 milhão e 5 milhões;
# MAGIC - **Experimento D1 (Etapa única com `Window`):** comparativo principal de processamento
# MAGIC   Spark em memória usando o mesmo operador determinístico `Window.partitionBy` da Silver;
# MAGIC - **Experimento D2 (Etapa única com `dropDuplicates`):** variante complementar em
# MAGIC   memória usando o operador heurístico `dropDuplicates`.
# MAGIC
# MAGIC **Relação com o artigo:** sustenta a **Seção 4.2** (estabilidade da deduplicação de 1 s),
# MAGIC a **Seção 4.3 (Tabela 1, coluna HDFS)**, a **Seção 4.6 (Tabela 4)** e a **Seção 4.7
# MAGIC (Tabela 5)**.
# MAGIC
# MAGIC **Como otimizar a execução:** ajuste as flags `RUN_EXP_*` abaixo caso deseje rodar apenas
# MAGIC um experimento específico em vez da bateria completa.

# COMMAND ----------

import os
import time
import json
from pyspark.sql import functions as F
from pyspark.sql.window import Window

CATALOG_NAME = "workspace"
RAW_HTTP_LOG = os.environ.get("RAW_HTTP_LOG", "/Volumes/tcc_dados/default/acesslogs/access.log")
HDFS_LOG_PATH = os.environ.get("HDFS_LOG_PATH", "/Volumes/workspace/gold/exports/HDFS_2k.log")
SUMMARY_PATH = f"/Volumes/{CATALOG_NAME}/gold/exports/spark_experiments_summary.json"

# Flags para execução seletiva dos experimentos
RUN_EXP_A_HDFS = True
RUN_EXP_B_DEDUP_STABILITY = True
RUN_EXP_C_SCALABILITY = True
RUN_EXP_D1_SINGLE_STAGE_WINDOW = True
RUN_EXP_D2_SINGLE_STAGE_DROPDUP = True

spark.sql(f"USE CATALOG {CATALOG_NAME}")
PATTERN_HTTP = r'^(\S+) \S+ \S+ \[(.*?)\] "(\S+) (\S+)[^"]*" (\d{3})(?: (\S+))?(?: "([^"]*)" "([^"]*)")?'
KEY_COLS_HTTP = ["ip", "timestamp_raw", "method", "endpoint", "status_raw"]

results = {}

# COMMAND ----------

# ==============================================================================
# EXPERIMENTO A: PERFIL HDFS (Loghub HDFS_2k.log) - Bronze e Silver (Tabela 1)
# ==============================================================================
if RUN_EXP_A_HDFS:
    t0_hdfs_total = time.time()
    t0_hdfs_bronze = time.time()

    hdfs_profile = {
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
    }

    df_raw_hdfs = spark.read.text(HDFS_LOG_PATH).withColumnRenamed("value", "_raw_line")
    for campo, idx in hdfs_profile["field_groups"].items():
        val = F.regexp_extract(F.col("_raw_line"), hdfs_profile["pattern"], idx)
        df_raw_hdfs = df_raw_hdfs.withColumn(campo, F.when(val == "", None).otherwise(val))

    cond_ok = F.col("timestamp_raw").isNotNull() & F.col("message").isNotNull()
    df_bronze_hdfs = (
        df_raw_hdfs
        .withColumn("_parsed_ok", cond_ok)
        .withColumn("_log_profile", F.lit("hdfs_text"))
        .withColumn("_ingestion_timestamp", F.current_timestamp())
    )

    spark.sql(f"DROP TABLE IF EXISTS {CATALOG_NAME}.bronze.hdfs_text_raw")
    df_bronze_hdfs.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG_NAME}.bronze.hdfs_text_raw")
    hdfs_bronze_time = time.time() - t0_hdfs_bronze

    t0_hdfs_silver = time.time()
    df_b_hdfs = spark.table(f"{CATALOG_NAME}.bronze.hdfs_text_raw")
    hdfs_total_bronze = df_b_hdfs.count()
    df_est_hdfs = df_b_hdfs.filter("_parsed_ok")
    df_quar_b_hdfs = df_b_hdfs.filter("NOT _parsed_ok").withColumn("_rejection_reason", F.lit("falha sintática Bronze"))

    df_tip_hdfs = df_est_hdfs.withColumn("event_timestamp", F.to_timestamp(F.col("timestamp_raw"), hdfs_profile["timestamp_format"]))
    SEVERITY_MAP = {
        "ERR": "ERROR", "ERROR": "ERROR", "FATAL": "CRITICAL", "CRIT": "CRITICAL",
        "CRITICAL": "CRITICAL", "WARN": "WARNING", "WARNING": "WARNING",
        "INFO": "INFO", "DEBUG": "DEBUG",
    }
    mapping_expr = F.create_map([F.lit(x) for pair in SEVERITY_MAP.items() for x in pair])
    df_cat_hdfs = df_tip_hdfs.withColumn(
        "category",
        F.coalesce(mapping_expr[F.upper(F.col("severity"))], F.upper(F.col("severity")))
    ).fillna("N/A", subset=["component"])

    antes_dedup_hdfs = df_cat_hdfs.count()
    w_hdfs = Window.partitionBy(*hdfs_profile["key_columns"]).orderBy(F.col("_ingestion_timestamp").desc())
    df_dedup_hdfs = df_cat_hdfs.withColumn("_rn", F.row_number().over(w_hdfs)).filter(F.col("_rn") == 1).drop("_rn")
    depois_dedup_hdfs = df_dedup_hdfs.count()
    duplicatas_hdfs = antes_dedup_hdfs - depois_dedup_hdfs

    df_valid_hdfs = df_dedup_hdfs.filter(F.col("event_timestamp").isNotNull())
    df_quar_s_hdfs = df_dedup_hdfs.filter(F.col("event_timestamp").isNull()).withColumn("_rejection_reason", F.lit("data/hora inválida Silver"))

    spark.sql(f"DROP TABLE IF EXISTS {CATALOG_NAME}.silver.hdfs_text_clean")
    spark.sql(f"DROP TABLE IF EXISTS {CATALOG_NAME}.silver.hdfs_text_quarantine")
    df_valid_hdfs.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG_NAME}.silver.hdfs_text_clean")
    df_quar_tot_hdfs = df_quar_b_hdfs.unionByName(df_quar_s_hdfs, allowMissingColumns=True)
    df_quar_tot_hdfs.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG_NAME}.silver.hdfs_text_quarantine")

    hdfs_valid_count = spark.table(f"{CATALOG_NAME}.silver.hdfs_text_clean").count()
    hdfs_quar_count = spark.table(f"{CATALOG_NAME}.silver.hdfs_text_quarantine").count()
    hdfs_silver_time = time.time() - t0_hdfs_silver
    hdfs_total_time = time.time() - t0_hdfs_total

    cat_counts = {
        r["category"]: r["count"]
        for r in spark.table(f"{CATALOG_NAME}.silver.hdfs_text_clean").groupBy("category").count().collect()
    }

    results["hdfs_experiment"] = {
        "total_bronze": hdfs_total_bronze,
        "duplicatas_removidas": duplicatas_hdfs,
        "quarentena_total": hdfs_quar_count,
        "silver_clean": hdfs_valid_count,
        "retencao_liquida_pct": round(hdfs_valid_count / hdfs_total_bronze * 100, 2),
        "tempo_bronze_s": round(hdfs_bronze_time, 2),
        "tempo_silver_s": round(hdfs_silver_time, 2),
        "tempo_total_s": round(hdfs_total_time, 2),
        "distribuicao_severidade": cat_counts,
    }
    print("Experimento A (HDFS):", results["hdfs_experiment"])

# COMMAND ----------

# ==============================================================================
# EXPERIMENTO B: EFEITO DA DEDUPLICAÇÃO NAS 451 JANELAS E 5 ANOMALIAS (Seção 4.2)
# ==============================================================================
if RUN_EXP_B_DEDUP_STABILITY:
    df_b_http = spark.table(f"{CATALOG_NAME}.bronze.apache_combined_raw").filter("_parsed_ok")
    df_b_http_ts = (
        df_b_http
        .withColumn("event_timestamp", F.to_timestamp(F.col("timestamp_raw"), "dd/MMM/yyyy:HH:mm:ss Z"))
        .withColumn("status_int", F.col("status_raw").cast("int"))
        .withColumn("is_err", F.when(F.col("status_int").between(400, 599), 1).otherwise(0))
    )
    df_win_pre_dedup = (
        df_b_http_ts
        .groupBy(F.window("event_timestamp", "15 minutes"))
        .agg(
            F.count("*").alias("total_requests"),
            F.sum("is_err").alias("total_erros"),
        )
        .withColumn("janela_inicio", F.col("window.start").cast("string"))
        .withColumn("taxa_erro", F.col("total_erros") / F.col("total_requests"))
        .withColumn("anomalia", F.col("taxa_erro") > 0.05)
    )
    pre_total_win = df_win_pre_dedup.count()
    pre_anom_rows = df_win_pre_dedup.filter("anomalia").orderBy("janela_inicio").collect()

    df_win_post_dedup = spark.table(f"{CATALOG_NAME}.gold.instruction_dataset")
    post_total_win = df_win_post_dedup.count()
    post_anom_rows = df_win_post_dedup.filter("anomalia").orderBy("janela_inicio").collect()

    results["dedup_impact_on_windows"] = {
        "janelas_antes_dedup": pre_total_win,
        "anomalias_antes_dedup": len(pre_anom_rows),
        "janelas_depois_dedup": post_total_win,
        "anomalias_depois_dedup": len(post_anom_rows),
        "detalhe_anomalias_antes": [
            {"janela": r["janela_inicio"], "req": r["total_requests"], "taxa_erro_pct": round(r["taxa_erro"] * 100, 2)}
            for r in pre_anom_rows
        ],
    }
    print("Experimento B (Estabilidade 1 s):", results["dedup_impact_on_windows"])

# COMMAND ----------

# ==============================================================================
# EXPERIMENTO C: ESCALABILIDADE ISOLADA DA SILVER (1M E 5M) - Seção 4.6 / Tabela 4
# ==============================================================================
if RUN_EXP_C_SCALABILITY:
    df_raw_sc = spark.read.text(RAW_HTTP_LOG).withColumnRenamed("value", "_raw_line")
    for campo, idx in [
        ("ip", 1), ("timestamp_raw", 2), ("method", 3), ("endpoint", 4),
        ("status_raw", 5), ("size_raw", 6), ("referer", 7), ("user_agent", 8),
    ]:
        val = F.regexp_extract(F.col("_raw_line"), PATTERN_HTTP, idx)
        df_raw_sc = df_raw_sc.withColumn(campo, F.when(val == "", None).otherwise(val))

    cond_ok_sc = (
        F.col("ip").isNotNull() & F.col("timestamp_raw").isNotNull() &
        F.col("method").isNotNull() & F.col("endpoint").isNotNull() &
        F.col("status_raw").isNotNull()
    )
    df_b_sc = df_raw_sc.withColumn("_parsed_ok", cond_ok_sc).withColumn("_ingestion_timestamp", F.current_timestamp())

    scalability_clean = {}
    for label, n_limit in [("1M", 1_000_000), ("5M", 5_000_000)]:
        t0 = time.time()
        df_sub = df_b_sc.limit(n_limit)
        df_est = df_sub.filter("_parsed_ok")
        n_malformed = n_limit - df_est.count()
        df_tip = df_est.withColumn("event_timestamp", F.to_timestamp(F.col("timestamp_raw"), "dd/MMM/yyyy:HH:mm:ss Z"))
        status_int = F.col("status_raw").cast("int")
        df_cat = df_tip.withColumn(
            "category",
            F.when(status_int.between(200, 299), "2xx_sucesso")
             .when(status_int.between(300, 399), "3xx_redirecionamento")
             .when(status_int.between(400, 499), "4xx_erro_cliente")
             .when(status_int.between(500, 599), "5xx_erro_servidor")
             .otherwise("desconhecido")
        ).fillna("N/A", subset=["referer", "user_agent"])

        w_sc = Window.partitionBy(*KEY_COLS_HTTP).orderBy(F.col("_ingestion_timestamp").desc())
        df_ded = df_cat.withColumn("_rn", F.row_number().over(w_sc)).filter(F.col("_rn") == 1).drop("_rn")
        df_val = df_ded.filter(F.col("event_timestamp").isNotNull())

        out_tbl = f"{CATALOG_NAME}.silver.apache_scale_{label}"
        spark.sql(f"DROP TABLE IF EXISTS {out_tbl}")
        df_val.write.format("delta").mode("overwrite").saveAsTable(out_tbl)
        n_clean = spark.table(out_tbl).count()
        dt = time.time() - t0
        spark.sql(f"DROP TABLE IF EXISTS {out_tbl}")

        scalability_clean[label] = {
            "input_rows": n_limit,
            "malformed": n_malformed,
            "clean_rows": n_clean,
            "duplicatas": n_limit - n_malformed - n_clean,
            "duplicatas_pct": round((n_limit - n_malformed - n_clean) / n_limit * 100, 2),
            "tempo_silver_s": round(dt, 2),
            "vazao_silver_reg_s": round(n_limit / dt, 0),
        }
        print(f"Experimento C (Escalabilidade {label}):", scalability_clean[label])

    results["scalability"] = scalability_clean

# COMMAND ----------

# ==============================================================================
# EXPERIMENTO D1: ETAPA ÚNICA EM MEMÓRIA COM Window.partitionBy (Tabela 5 - Principal)
# ==============================================================================
if RUN_EXP_D1_SINGLE_STAGE_WINDOW:
    t0 = time.time()
    df_raw_w = spark.read.text(RAW_HTTP_LOG).withColumnRenamed("value", "_raw_line")
    for campo, idx in [
        ("ip", 1), ("timestamp_raw", 2), ("method", 3), ("endpoint", 4),
        ("status_raw", 5), ("bytes_raw", 6), ("referer", 7), ("user_agent", 8),
    ]:
        val = F.regexp_extract(F.col("_raw_line"), PATTERN_HTTP, idx)
        df_raw_w = df_raw_w.withColumn(campo, F.when(val == "", None).otherwise(val))

    df_est_w = (
        df_raw_w
        .withColumn("_ingestion_timestamp", F.current_timestamp())
        .filter(
            F.col("ip").isNotNull() & F.col("timestamp_raw").isNotNull() &
            F.col("method").isNotNull() & F.col("endpoint").isNotNull() &
            F.col("status_raw").isNotNull()
        )
        .withColumn("event_timestamp", F.to_timestamp(F.col("timestamp_raw"), "dd/MMM/yyyy:HH:mm:ss Z"))
        .withColumn("status_int", F.col("status_raw").cast("int"))
        .fillna("N/A", subset=["referer", "user_agent"])
    )

    w = Window.partitionBy(*KEY_COLS_HTTP).orderBy(F.col("_ingestion_timestamp").desc())
    df_dedup_w = (
        df_est_w
        .withColumn("_rn", F.row_number().over(w))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
        .filter(F.col("event_timestamp").isNotNull())
    )

    df_gold_w = (
        df_dedup_w
        .groupBy(F.window("event_timestamp", "15 minutes"))
        .agg(
            F.count("*").alias("total_requests"),
            F.sum(F.when(F.col("status_int").between(400, 499), 1).otherwise(0)).alias("erros_4xx"),
            F.sum(F.when(F.col("status_int").between(500, 599), 1).otherwise(0)).alias("erros_5xx"),
            F.countDistinct("ip").alias("ips_unicos"),
            F.countDistinct("endpoint").alias("endpoints_unicos"),
        )
        .withColumn("taxa_erro", (F.col("erros_4xx") + F.col("erros_5xx")) / F.col("total_requests"))
        .withColumn("anomalia", F.col("taxa_erro") > 0.05)
    )

    bench_w_tbl = f"{CATALOG_NAME}.gold.single_stage_window_benchmark"
    spark.sql(f"DROP TABLE IF EXISTS {bench_w_tbl}")
    df_gold_w.write.format("delta").mode("overwrite").saveAsTable(bench_w_tbl)
    n_win_w = spark.table(bench_w_tbl).count()
    dt_w = time.time() - t0
    spark.sql(f"DROP TABLE IF EXISTS {bench_w_tbl}")

    results["single_stage_window"] = {
        "janelas_geradas": n_win_w,
        "tempo_total_s": round(dt_w, 2),
        "vazao_reg_s": round(10365152 / dt_w, 0),
    }
    print("Experimento D1 (Etapa única com Window):", results["single_stage_window"])

# COMMAND ----------

# ==============================================================================
# EXPERIMENTO D2: ETAPA ÚNICA EM MEMÓRIA COM dropDuplicates (Tabela 5 - Variante)
# ==============================================================================
if RUN_EXP_D2_SINGLE_STAGE_DROPDUP:
    t0_single = time.time()
    df_raw_direct = spark.read.text(RAW_HTTP_LOG).withColumnRenamed("value", "_raw_line")
    for campo, idx in [("ip", 1), ("timestamp_raw", 2), ("method", 3), ("endpoint", 4), ("status_raw", 5)]:
        val = F.regexp_extract(F.col("_raw_line"), PATTERN_HTTP, idx)
        df_raw_direct = df_raw_direct.withColumn(campo, F.when(val == "", None).otherwise(val))

    df_direct_clean = (
        df_raw_direct
        .filter(
            F.col("ip").isNotNull() & F.col("timestamp_raw").isNotNull() &
            F.col("method").isNotNull() & F.col("endpoint").isNotNull() &
            F.col("status_raw").isNotNull()
        )
        .dropDuplicates(KEY_COLS_HTTP)
        .withColumn("event_timestamp", F.to_timestamp(F.col("timestamp_raw"), "dd/MMM/yyyy:HH:mm:ss Z"))
        .withColumn("status_int", F.col("status_raw").cast("int"))
    )

    df_direct_gold = (
        df_direct_clean
        .groupBy(F.window("event_timestamp", "15 minutes"))
        .agg(
            F.count("*").alias("total_requests"),
            F.sum(F.when(F.col("status_int").between(400, 499), 1).otherwise(0)).alias("erros_4xx"),
            F.sum(F.when(F.col("status_int").between(500, 599), 1).otherwise(0)).alias("erros_5xx"),
            F.countDistinct("ip").alias("ips_unicos"),
            F.countDistinct("endpoint").alias("endpoints_unicos"),
        )
        .withColumn("taxa_erro", (F.col("erros_4xx") + F.col("erros_5xx")) / F.col("total_requests"))
        .withColumn("anomalia", F.col("taxa_erro") > 0.05)
    )

    bench_d_tbl = f"{CATALOG_NAME}.gold.single_stage_etl_benchmark"
    spark.sql(f"DROP TABLE IF EXISTS {bench_d_tbl}")
    df_direct_gold.write.format("delta").mode("overwrite").saveAsTable(bench_d_tbl)
    n_win_direct = spark.table(bench_d_tbl).count()
    dt_single = time.time() - t0_single
    spark.sql(f"DROP TABLE IF EXISTS {bench_d_tbl}")

    results["single_stage_drop_duplicates"] = {
        "janelas_geradas": n_win_direct,
        "tempo_total_s": round(dt_single, 2),
        "vazao_reg_s": round(10365152 / dt_single, 0),
    }
    print("Experimento D2 (Etapa única com dropDuplicates):", results["single_stage_drop_duplicates"])

# COMMAND ----------

with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"Resumo salvo em {SUMMARY_PATH}")
dbutils.notebook.exit(json.dumps(results, ensure_ascii=False))
