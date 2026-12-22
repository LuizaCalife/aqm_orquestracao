# Databricks notebook source
# MAGIC %md
# MAGIC # Análise Exploratória da Base Complementar de Clientes (`client_hostname.csv`)
# MAGIC
# MAGIC **O que faz este arquivo:** realiza inspeção inicial de qualidade e distribuição sobre o
# MAGIC arquivo auxiliar `client_hostname.csv` que acompanha o conjunto do Kaggle (volume de
# MAGIC registros, nulos, IPs únicos, faixas de rede, resoluções de hostname, aliases e IPs
# MAGIC privados/reservados).
# MAGIC
# MAGIC **Relação com o artigo:** corresponde à etapa 02 da **Seção 3.4 (prospecção e inspeção
# MAGIC exploratória da base do Kaggle)** que precedeu a definição dos filtros da camada Silver.

# COMMAND ----------

from pyspark.sql import functions as F

LOG_FILE_PATH = "/Volumes/tcc_dados/default/acesslogs/client_hostname.csv"

df = (
    spark.read
    .option("header", "true")
    .option("inferSchema", "true")
    .csv(LOG_FILE_PATH)
)

print(f"Total de registros: {df.count():,}")
print(f"Total de colunas:   {len(df.columns)}\n")
df.printSchema()

# COMMAND ----------

print("Primeiras 10 linhas do arquivo:\n")
df.show(10, truncate=False)

# COMMAND ----------

# Relatório de qualidade (nulos e cardinalidade por coluna)
total = df.count()
print("RELATÓRIO DE QUALIDADE DOS DADOS")
print("=" * 50)
print(f"Total de registros: {total:,}\n")
print(f"{'Coluna':<20} {'Nulos':>10} {'%Nulo':>8} {'Únicos':>10}")
print("-" * 50)

for col in df.columns:
    nulls = df.filter(F.col(col).isNull() | (F.col(col) == "")).count()
    uniques = df.select(col).distinct().count()
    pct = (nulls / total) * 100
    print(f"{col:<20} {nulls:>10,} {pct:>7.1f}% {uniques:>10,}")

# COMMAND ----------

# Distribuição de IPs e faixas de rede (/8)
print("\nANÁLISE DOS IPs (coluna 'client')")
print("=" * 50)
total_ips = df.select("client").distinct().count()
print(f"Total de IPs únicos: {total_ips:,}")

df_ips = df.withColumn(
    "network_class",
    F.concat(F.split(F.col("client"), r"\.").getItem(0), F.lit(".x.x.x"))
)

print("\nTop 20 faixas de rede (/8) com mais clientes:")
df_ips.groupBy("network_class").count().orderBy("count", ascending=False).show(20, truncate=False)

# COMMAND ----------

# Análise de resolução de hostnames, TLDs e provedores
print("\nANÁLISE DOS HOSTNAMES")
print("=" * 50)
df_resolved = df.filter(~F.col("hostname").contains("[Errno"))
df_errors = df.filter(F.col("hostname").contains("[Errno"))

total_resolved = df_resolved.count()
total_errors = df_errors.count()

print(f"IPs com hostname resolvido: {total_resolved:,} ({total_resolved / total * 100:.1f}%)")
print(f"IPs com erro de resolução:  {total_errors:,} ({total_errors / total * 100:.1f}%)")

df_tld = df_resolved.withColumn("tld", F.regexp_extract("hostname", r"\.([a-zA-Z]+)$", 1))
print("\nTop 20 domínios de primeiro nível (TLD):")
df_tld.groupBy("tld").count().orderBy("count", ascending=False).show(20)

print("\nTop 20 provedores por hostname:")
df_provider = df_resolved.withColumn("provider", F.regexp_extract("hostname", r"([^.]+)\.[a-zA-Z]+$", 1))
df_provider.groupBy("provider").count().orderBy("count", ascending=False).show(20, truncate=False)

# COMMAND ----------

# Análise da coluna alias_list
print("\nANÁLISE DOS ALIASES (alias_list)")
print("=" * 50)
df_alias = df.withColumn(
    "alias_type",
    F.when(F.col("alias_list").contains("[Errno 1] Unknown host"), "Sem resolução DNS")
     .when(F.col("alias_list").isNull(), "Nulo")
     .when(F.col("alias_list") == "[]", "Lista vazia")
     .otherwise("Com alias")
)
df_alias.groupBy("alias_type").count().orderBy("count", ascending=False).show()

df.filter(
    ~F.col("alias_list").contains("[Errno") &
    F.col("alias_list").isNotNull() &
    (F.col("alias_list") != "[]")
).show(10, truncate=False)

# COMMAND ----------

# Análise da coluna address_list
print("\nANÁLISE DOS ENDEREÇOS REVERSOS (address_list)")
print("=" * 50)
df_addr = df.withColumn(
    "has_address",
    F.when(F.col("address_list").isNull(), "Nulo")
     .when(F.col("address_list") == "[]", "Lista vazia")
     .otherwise("Com endereço")
)
df_addr.groupBy("has_address").count().orderBy("count", ascending=False).show()

df.filter(F.col("address_list").isNotNull() & (F.col("address_list") != "[]")).show(10, truncate=False)

# COMMAND ----------

# Classificação de faixas de IP (público vs. privado/reservado)
print("\nCLASSIFICAÇÃO DE FAIXAS DE IP")
print("=" * 50)
df_suspicious = df.withColumn(
    "ip_type",
    F.when(F.col("client").startswith("10."), "IP Privado (10.x)")
     .when(F.col("client").startswith("192.168."), "IP Privado (192.168.x)")
     .when(F.col("client").startswith("172."), "IP Privado (172.x)")
     .when(F.col("client").startswith("127."), "Loopback")
     .when(F.col("client").startswith("0."), "IP Inválido")
     .otherwise("IP Público")
)
df_suspicious.groupBy("ip_type").count().orderBy("count", ascending=False).show()

# COMMAND ----------

# Resumo consolidado da análise exploratória
total_alias = df.filter(
    ~F.col("alias_list").contains("[Errno") &
    F.col("alias_list").isNotNull() &
    (F.col("alias_list") != "[]")
).count()

print(f"Total de registros:       {total:>10,}")
print(f"IPs únicos:               {total_ips:>10,}")
print(f"Hostnames resolvidos:     {total_resolved:>10,} ({total_resolved / total * 100:.1f}%)")
print(f"Erros de resolução DNS:   {total_errors:>10,} ({total_errors / total * 100:.1f}%)")
print(f"Registros com alias:      {total_alias:>10,}")
