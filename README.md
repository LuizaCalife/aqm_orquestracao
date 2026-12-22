# Arquitetura Medallion Orquestrada para Preparação de Conjuntos de Dados de Instrução: Engenharia e Governança de Logs Operacionais

Repositório oficial dos notebooks e experimentos do Trabalho de Conclusão de Curso em Ciência da Computação na **CESAR School**.

- **Autora:** Maria Luiza Calife Durão de Figueiredo (`mlcdf@cesar.school`)
- **Orientador:** Prof. Dr. Carlos Diego Cavalcanti Pereira (`cdcp@cesar.school`)

---

## Visão Geral

Este projeto implementa e avalia uma esteira automatizada de engenharia e governança de dados baseada na **Arquitetura Medallion** (camadas Bronze, Silver e Gold sobre **Delta Lake** no **Databricks**), com catálogo declarativo de perfis de log (`LOG_PROFILES`), quarentena transacional alinhada à norma **ISO/IEC 5259-2**, reconciliação contábil exata de 10,36 milhões de registros HTTP e estudo de caso complementar de consumo da camada Gold com o modelo `google/gemma-2-2b-it` (via QLoRA).

---

## Estrutura do Repositório e Relação com o Artigo

Os notebooks seguem uma ordem linear de execução (`00` a `08`), com os scripts de apoio isolados na pasta `auxiliares/`:

| Arquivo | O que faz | Referência no Artigo |
| :--- | :--- | :--- |
| `00_download_dataset.py` | Baixa e extrai a base pública de logs HTTP do Kaggle (10,36M de linhas, 3,5 GB) para o Volume do Databricks. | Seções 3.3 e 3.4 |
| `01_bronze_ingestion.py` | Define o catálogo declarativo `LOG_PROFILES` e executa a ingestão somente inserção na camada Bronze (Delta Lake). | Seção 4.1, Quadro 3 e Tabela 1 |
| `02_silver_cleaning.py` | Executa padronização, categorização, remoção determinística de duplicatas por janela (`Window`) e quarentena (ISO/IEC 5259-2). | Seções 4.2, 4.3, Quadro 4 e Tabela 1 |
| `03_gold_layer.py` | Agrega os logs limpos em 451 janelas de 15 min, identifica o endereço mais afetado e gera o conjunto Alpaca em Delta e JSONL. | Seção 4.4 e Quadro 5 |
| `04_finetuning_lora.py` | Executa o ajuste fino QLoRA (`google/gemma-2-2b-it`) sobre a distribuição natural desbalanceada (405 treino / 46 teste). | Seção 4.5, Tabelas 2 e 3 |
| `05_avaliacao_insights.py` | Compara Regra Estática, Modelo Base e LoRA Desbalanceado na detecção de anomalias e na sondagem de retenção fora do domínio. | Seção 4.5, Tabela 3 e Quadro 6 |
| `06_experimentos_spark.py` | Consolida os ensaios de extensibilidade HDFS, estabilidade da deduplicação de 1 s, escalabilidade isolada (1M e 5M) e comparativo de etapa única (`Window` e `dropDuplicates`). | Seções 4.2, 4.3 (Tabela 1), 4.6 (Tabela 4) e 4.7 (Tabela 5) |
| `07_rebalanceamento_lora_gpu.py` | Aplica o protocolo anti-vazamento (separação prévia treino/teste + sobreamostragem 50x no treino) e avalia o QLoRA em GPU. | Seções 4.4, 4.5, Tabela 3 e Quadro 6 |
| `08_validacao_cruzada_loo.py` | Executa a validação cruzada em 5 dobras deixando uma janela anômala de fora por vez (`FOLDS_TO_RUN`). | Seções 4.4 e 4.5 (Tabela 3) |
| `auxiliares/analise_exploratoria.py` | Inspeção exploratória inicial da base auxiliar `client_hostname.csv`. | Seção 3.4 (etapa 02) |
| `auxiliares/hw_info.py` | Registra núcleos de CPU, memória RAM e versão do Apache Spark do cluster. | Seções 3.1 e 4.3 |

---

## Como Rodar o Código (Passo a Passo)

### 1. Pré-requisitos de ambiente
- **Engenharia de dados (`00` a `03` e `06`):** workspace Databricks com Unity Catalog e cluster Serverless ou Spark 3.5+ (experimentos originais executados em nó único Serverless com 4 vCPUs, 15,3 GB RAM e Photon).
- **Estudo de caso QLoRA (`04`, `05`, `07` e `08`):** instância com GPU de pelo menos 24 GB de VRAM (experimentos originais em 1x NVIDIA A10G, `bfloat16` e `seed = 42`).

### 2. Criar o Volume de entrada no Databricks
Antes de executar o notebook `00`, crie o catálogo e o volume para receber os logs brutos (ou defina a variável de ambiente `RAW_LOGS_DIR` / `RAW_HTTP_LOG` apontando para um volume já existente):

```sql
CREATE CATALOG IF NOT EXISTS tcc_dados;
CREATE SCHEMA IF NOT EXISTS tcc_dados.default;
CREATE VOLUME IF NOT EXISTS tcc_dados.default.acesslogs;
```

Os schemas `bronze`, `silver` e `gold` e os volumes `exports` e `models` no catálogo `workspace` são criados automaticamente pelo notebook `01_bronze_ingestion.py`.

### 3. Configurar credenciais via variáveis de ambiente
Nenhuma chave ou senha é versionada neste repositório. Antes de executar os notebooks que acessam serviços externos, configure no cluster (ou via Databricks Secrets):
- `KAGGLE_USERNAME` e `KAGGLE_KEY` (ou `~/.kaggle/kaggle.json`): usados em `00_download_dataset.py` para baixar a base pública de logs HTTP.
- `HF_TOKEN`: token de leitura do Hugging Face, após aceitar a licença do modelo `google/gemma-2-2b-it` no Hugging Face Hub (usado nos notebooks `04`, `05`, `07` e `08`).

### 4. Ordem recomendada de execução
1. **Fluxo principal de dados (Medallion):** execute na ordem `00` -> `01` -> `02` -> `03`. No Databricks Workflows, as etapas `01`, `02` e `03` podem ser encadeadas como tarefas dependentes em uma única rotina automatizada.
2. **Experimentos de engenharia de dados:** após rodar `01` a `03`, copie o arquivo `HDFS_2k.log` (Loghub) para `/Volumes/workspace/gold/exports/HDFS_2k.log` e execute `06_experimentos_spark.py`.
3. **Estudo de caso com QLoRA (GPU):** com o arquivo `/Volumes/workspace/gold/exports/instruction_dataset.jsonl` gerado pela camada Gold, execute `04` -> `05` (cenário desbalanceado) e depois `07` -> `08` (cenário rebalanceado e validação cruzada em 5 dobras).

---

## O que Foi Otimizado para Facilitar a Implementação e Reutilização

Ao preparar este repositório público a partir dos notebooks originais do Databricks, foram aplicadas otimizações estruturais para simplificar a manutenção, reduzir erros de ambiente e facilitar adaptações futuras:

- **Unificação dos experimentos Spark (`06_experimentos_spark.py`):** os ensaios de HDFS, estabilidade da deduplicação de 1 s, escalabilidade isolada (1M e 5M) e etapa única (`Window` e `dropDuplicates`), originalmente distribuídos em três notebooks (`06`, `06b` e `06c`), foram consolidados em um único arquivo com flags de controle (`RUN_EXP_A_HDFS`, `RUN_EXP_B_DEDUP_STABILITY`, `RUN_EXP_C_SCALABILITY`, `RUN_EXP_D1_SINGLE_STAGE_WINDOW`, `RUN_EXP_D2_SINGLE_STAGE_DROPDUP`). Isso evita duplicação de código e permite reexecutar apenas o ensaio desejado.
- **Unificação da validação cruzada LOO (`08_validacao_cruzada_loo.py`):** os três notebooks parciais (`part0`, `part12` e `part34`), originalmente separados para respeitar limites de tempo de GPU, foram reunidos em um único script parametrizado pela lista `FOLDS_TO_RUN = [0, 1, 2, 3, 4]`, com liberação explícita de memória de GPU (`gc.collect()` e `torch.cuda.empty_cache()`) entre dobras. Quem tiver menos tempo de execução pode simplesmente ajustar a lista para rodar subconjuntos de dobras.
- **Separação de scripts auxiliares (`auxiliares/`):** os códigos exploratórios e de inspeção de hardware foram movidos para uma pasta dedicada, deixando a raiz focada exclusivamente na linha de execução `00` a `08`.
- **Parametrização de caminhos e credenciais:** todas as chaves de API foram substituídas por variáveis de ambiente com validação explícita antes da execução, e os caminhos de entrada podem ser ajustados no topo de cada notebook sem alterar a lógica de processamento.
- **Compatibilidade com importação direta no Databricks:** as chamadas `dbutils.library.restartPython()` foram isoladas em células próprias (`# COMMAND ----------`) após `%pip install`, evitando falhas de interpretação ao importar os arquivos `.py` em novos workspaces.

---

## Como Adaptar para Outros Formatos de Log (Evoluções Futuras)

Para aplicar esta esteira a um novo tipo de log (por exemplo, Nginx, Kubernetes, firewall ou logs de aplicação em JSON):
1. Adicione uma nova entrada no dicionário `LOG_PROFILES` em `01_bronze_ingestion.py` e `02_silver_cleaning.py` definindo expressão regular (ou leitura JSON), campos obrigatórios, formato de data/hora, regra de categorização e colunas de chave de unicidade.
2. Altere apenas a variável `PROFILE_NAME` no topo dos notebooks `01`, `02` e `03`.
3. Caso o volume de entrada ultrapasse ~5 milhões de registros em um único lote e a janela de deduplicação comece a sofrer pressão de memória em nó único, escale horizontalmente o cluster Spark para múltiplos nós de trabalho sem necessidade de alterar o código.

---

## Bases Públicas Utilizadas

- [Kaggle Web Server Access Logs](https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs) (Dabbas, 2019)
- [Loghub HDFS_2k.log](https://github.com/logpai/loghub) (Zhu et al., 2023)
