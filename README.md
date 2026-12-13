# streamflow-gp

Código para baixar séries de vazão diária de rios do U.S. Geological Survey (USGS), montar uma base comum e comparar três modelos probabilísticos nessa base: GP Student-t, RGP-t e Bayesian GPLVM.

## Status atual

Os dados vão de 2010-01-01 a 2025-12-31 e cobrem três estados (California, Montana e Minnesota). A base usada pelos modelos tem 200 estações.

O que está pronto:

- download das séries (`src/download.py`), que retoma de onde parou se a execução cair;
- tabela de modelagem (`src/model_data.py`), com rótulos de anomalia tirados dos códigos de qualidade da USGS, blocos cronológicos, dias escondidos para avaliação e normalização;
- tarefa de forecast e métricas comuns aos três modelos (`src/forecast.py` e `src/evaluation.py`);
- os três modelos: `src/model1_gp.py`, `src/model2_rgp.py` e `src/gplvm3/`;
- estudo de caso com os três modelos na estação `USGS-11224000` (notebooks `08` a `13`). O protocolo está em [`docs/caso_unico.md`](docs/caso_unico.md) e os resultados em [`docs/artigo/resultados.md`](docs/artigo/resultados.md).

O projeto é um trabalho em grupo da disciplina de Aprendizagem de Máquina Probabilística (MDCC/UFC, 2026.2). A divisão está em [Autoria](#autoria).

Para reproduzir, comece por [Do download à base dos modelos](#do-download-à-base-dos-modelos). A sequência dos notebooks está em [Ordem dos notebooks](#ordem-dos-notebooks).

## Objetivo e escopo dos modelos

Queremos prever a vazão à frente em séries com dias faltantes, ciclo anual e anomalias, e também apontar quais dias são anômalos. Os três modelos são avaliados da mesma forma, com a mesma base.

A parte comum (base, entradas de cada modelo, tarefa de forecast, linhas de base e métricas) é compartilhada. Cada integrante do grupo implementou um modelo.

| Requisito                           | Como a pipeline oferece                                                                                                                                  | GP Student-t                                              | RGP-t                                                         | Bayesian GPLVM                                                                           |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Prever (forecast)                   | origens e horizontes ajustáveis, entrada cortada na origem, persistência e climatologia como linhas de base ([Forecast](#forecast-origens-e-horizontes)) | condiciona nos visíveis até a origem e extrapola o kernel | lê a sequência cortada na origem e simula os estados à frente | dinâmica sobre os códigos latentes da sequência de janelas, projetada a partir da origem |
| Reconstruir faltantes com incerteza | dias escondidos de propósito (`escondido_aval`), sem imputação                                                                                           | prevê nos dias escondidos                                 | idem                                                          | reconstrói as células escondidas da janela                                               |
| Robusto a faltantes                 | máscaras; nenhum NaN nas entradas                                                                                                                        | usa só os dias visíveis                                   | máscara no ELBO                                               | máscara na verossimilhança                                                               |
| Sazonalidade                        | ciclo anual preservado; seno/cosseno do dia do ano disponíveis                                                                                           | kernel periódico sobre `t`                                | `add_seasonal_channels` na entrada                            | `sazonal` de cada janela na dinâmica                                                     |
| Robusto a anomalias                 | dias com problema entram no treino, sem rótulo                                                                                                           | verossimilhança Student-t                                 | Student-t                                                     | Student-t                                                                                |
| Detectar anomalias                  | rótulos dos qualificadores, limiar da calibração, métricas no teste                                                                                      | escore 1/E[τ]                                             | escore 1/E[τ]                                                 | −ELBO da janela                                                                          |

Cada modelo entrega, no mesmo formato:

1. Reconstrução e detecção: uma linha por (estação, dia) com `sensor_id`, `t`, `media`, `q025`, `q975`, `escore` (e `logp`, opcional), mais `alerta` (`add_alerts`, com o limiar da calibração). Veja [Saída dos modelos](#saída-dos-modelos-detecção-de-anomalias).
2. Forecast: uma linha por (estação, origem, horizonte) com `sensor_id`, `origem`, `h`, `media`, `q025`, `q975` (e `logp`, opcional), para as origens e horizontes de `ForecastConfig()` (padrão da comparação).
3. Métricas no `teste`, calculadas uma vez: reconstrução, detecção e forecast por horizonte, junto com as linhas de base (climatologia e persistência). O limiar de alerta e os fatores conformais vêm da `calibracao`.

Regras comuns: parâmetros ajustados só no `treino`; hiperparâmetros escolhidos na `validacao`; limiar de alerta e fatores conformais na `calibracao`; nada é ajustado no `teste`. O relatório técnico previa otimização Bayesiana com BoTorch. Se um modelo usar outra ferramenta, isso precisa aparecer na comparação.

### Escolha dos hiperparâmetros

A regra é a mesma nos três modelos e foi fixada antes de rodar. Cada candidato é treinado só no `treino` das estações de desenvolvimento, com o mesmo número de iterações para todos, e avaliado na `validacao`.

1. `posto_is`: posto do candidato pelo interval score do forecast em cada horizonte (h = 1, 7, 30), com a média dos três postos. Assim cada horizonte pesa igual, mesmo com o erro de h = 30 sendo maior.
2. `posto_nlpd`: posto pelo NLPD nos dias escondidos da `validacao` (reconstrução).
3. Nota = média de `posto_is` e `posto_nlpd`; vence a menor. Empate: menor interval score médio em h = 1, 7, 30.

Limitações:

- o posto ignora a distância entre candidatos, por isso os valores também são mostrados;
- o NLPD mede a reconstrução de dias normais, porque os escondidos são sorteados só entre dias sem rótulo;
- a detecção ficou fora da regra. Há poucos dias rotulados na `validacao` das estações de desenvolvimento, e a AUC da validação aparece só como aviso.

No Modelo 1, a implementação está em `ordenar_candidatos`, no `notebooks/07_modelo1_gp.ipynb`; no estudo de caso, em `src/caso_unico.py`, com a regra dos 2% como sensibilidade.

### Estudo de caso numa estação

Os três modelos rodam na `USGS-11224000` com o mesmo protocolo, que está em `src/caso_unico.py`. O notebook `08` descreve a estação, os notebooks `09` a `11` têm um modelo cada, o `12` compara os três e o `13` faz uma projeção longa sobre o teste. As decisões fixadas antes de rodar e as limitações estão em [`docs/caso_unico.md`](docs/caso_unico.md).

## Pipeline de cada modelo

Antes, rode o `01_download`, o `02_serie_modelos` e o notebook de entradas do modelo (`04`, `05` ou `06`). O `07_modelo1_gp` segue os passos abaixo.

Passo 0, igual para todos: ler a base e a tarefa de forecast.

```python
NOME = "serie_2010_2025_200est"
serie = pd.read_parquet(EXPORT_ROOT / f"{NOME}.parquet")                     # rótulos e alvos da avaliação
stats = pd.read_csv(EXPORT_ROOT / f"{NOME}_stats.csv", index_col="sensor_id")  # para voltar a ft³/s

FORECAST = ForecastConfig()                  # padrão da comparação: horizons=(1, 7, 30), origin_step=30
alvos = forecast_targets(serie, FORECAST)    # uma linha por (estação, origem, h)
origens = forecast_origins(serie, FORECAST)
```

Passos 1 a 5, que mudam de um modelo para outro:

| Passo                          | 1. GP Student-t                                                                                                                                                        | 2. RGP-t                                                                                          | 3. Bayesian GPLVM                                                                                                                                                             |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Ler a entrada               | `load_inputs(NOME, "modelo1_gp")` → `gp_arrays(entradas, sid)` (local) ou `gp_global_arrays(entradas)` (global)                                                        | `load_inputs(NOME, "modelo2_rgp")` → `rgp_arrays(entradas)` → `add_seasonal_channels(rgp, serie)` | `load_inputs(NOME, "modelo3_gplvm")` → `gplvm_arrays` (janelas) e `load_inputs(NOME, "modelo3_gplvm_dinamica")` → `gplvm_sequence_arrays` (sequência)                         |
| 2. Ajustar (só treino)         | GP variacional com verossimilhança Student-t e kernel periódico × RBF + RBF, em `t_train`/`y_train`                                                                    | ELBO com verossimilhança Student-t só nos dias de `fit_mask`                                      | GPLVM com Student-t nas janelas de `select_split(gl, "treino")`, com a máscara; depois, a dinâmica x_{k+1} = f(x_k, sazonal) nas janelas da sequência com `split == "treino"` |
| 3. Hiperparâmetros (validação) | ν, número de pontos de indução e termo de curto prazo (o período anual é fixo): pelo NLPD nos escondidos da validação e pelo erro de forecast nas origens da validação | idem, mais o tamanho da RNN                                                                       | idem, mais a dimensão latente e o tamanho da janela                                                                                                                           |
| 4. Reconstruir e pontuar       | prever em todos os dias, condicionando em `t_context`; escore 1/E[τ]                                                                                                   | ler a sequência e prever os dias de cada bloco; escore 1/E[τ]                                     | inferir q(X) de cada janela com os parâmetros congelados; escore −ELBO da janela, repetido nos dias (`windows_to_days`)                                                       |
| 5. Forecast em cada origem     | `gp_forecast_inputs` (ou `gp_global_forecast_inputs`) → prever `t_pred`                                                                                                | `rgp_forecast_inputs`: a RNN lê só até a origem e simula os estados à frente                      | `gplvm_forecast_inputs`: inferir os códigos das janelas já vistas, projetar a dinâmica e decodificar os `alvos`                                                               |

Passos 6 e 7, iguais para todos: calibrar e medir.

```python
# 6. Calibração: limiar de alerta e fatores conformais (nunca no teste)
limiar = threshold_from_calibration(serie, out, quantile=0.99)
out = apply_conformal(add_alerts(out, limiar), conformal_factor(serie, out))
prev = apply_forecast_conformal(prev, forecast_conformal_factors(alvos, prev))   # um fator por horizonte

# 7. Teste, uma vez só, junto com as linhas de base (persistence_forecast, climatology_forecast)
reconstruction_metrics(serie, out, split="teste")
detection_metrics(serie, out, limiar, split="teste"); detection_by_group(serie, out, limiar, split="teste")
forecast_metrics(alvos, prev, split="teste")
```

`out` é a saída de reconstrução e detecção (uma linha por estação e dia) e `prev` é a saída de forecast (uma linha por estação, origem e horizonte); os formatos estão em [Objetivo e escopo dos modelos](#objetivo-e-escopo-dos-modelos). As duas ficam na pasta do modelo, em `data/exports/<NOME>/<modelo>/resultados.parquet` e `forecast.parquet`. A seção 7 do `03_guia_bases_modelos.ipynb` mostra os passos 0, 5, 6 e 7 em uso com as linhas de base.

## Estrutura do repositório

```text
streamflow-gp/
├── .env
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── analysis.parquet
│   ├── exports/
│   │   ├── serie_2010_2025_200est.parquet         (a serie usada por todos os modelos; 02)
│   │   ├── serie_2010_2025_200est_stats.csv       (média e desvio por estação; 02)
│   │   ├── serie_2010_2025_200est_config.json     (configurações que geraram a serie; 02)
│   │   └── serie_2010_2025_200est/                (entradas geradas a partir desta serie)
│   │       ├── modelo1_gp/
│   │       │   ├── entradas.parquet               (uma linha por estação e dia; 04)
│   │       │   └── config.json
│   │       ├── modelo2_rgp/
│   │       │   ├── entradas.parquet               (uma linha por estação e dia; 05)
│   │       │   └── config.json
│   │       ├── modelo3_gplvm/
│   │       │   ├── janelas.parquet                (uma linha por janela; 06)
│   │       │   └── config.json
│   │       └── modelo3_gplvm_dinamica/
│   │           ├── sequencia.parquet              (sequência de janelas por estação, para o forecast; 06)
│   │           └── config.json
│   └── usgs/
│       ├── interim/                                        (reservado para intermediários)
│       ├── processed/
│       │   ├── catalog_stations.csv
│       │   ├── continuous_series_catalog.csv
│       │   ├── pares_nldi_UM_150km.csv
│       │   ├── pares_nldi_UT_150km.csv
│       │   ├── stations_full.parquet
│       │   └── stations_no_zero_continuous_candidates.csv
│       └── raw/
│           ├── parquets/                                   (gerado por src/download.py)
│           │   ├── catalog_timeseries.parquet              (catálogo de séries, cache)
│           │   ├── sites_ST_<estado>_all.parquet           (locais Stream por estado, cache)
│           │   ├── daily_00060_00003_2010-01-01_2025-12-31/
│           │   │   └── <time_series_id>.parquet            (uma série por arquivo)
│           │   ├── daily_00060_00003_2010-01-01_2025-12-31_selected.csv
│           │   └── df_full_2010-01-01_2025-12-31.parquet   (tabela série × dia, opcional)
│           ├── backup/                                     (downloads antigos, 2010–2024, por lote)
│           └── continuous/
├── docs/
│   ├── caso_unico.md                      (protocolo do estudo de caso)
│   └── artigo/                            (resultados e figuras do estudo de caso)
├── notebooks/
│   ├── 01_download.ipynb                  (baixa as séries da API)
│   ├── 02_serie_modelos.ipynb             (monta, confere e salva a serie)
│   ├── 03_guia_bases_modelos.ipynb        (guia: entradas, saídas e métricas dos modelos)
│   ├── 04_entradas_modelo1_gp.ipynb       (gera e salva a entrada do Modelo 1)
│   ├── 05_entradas_modelo2_rgp.ipynb      (gera e salva a entrada do Modelo 2)
│   ├── 06_entradas_modelo3_gplvm.ipynb    (gera e salva a entrada do Modelo 3)
│   ├── 07_modelo1_gp.ipynb                (Modelo 1: ajuste, seleção e rodada final)
│   ├── 08_caso_unico_descritiva.ipynb     (estudo de caso: descrição da estação)
│   ├── 09_caso_unico_modelo1.ipynb        (estudo de caso: GP Student-t)
│   ├── 10_caso_unico_modelo2.ipynb        (estudo de caso: RGP-t)
│   ├── 11_caso_unico_modelo3.ipynb        (estudo de caso: Bayesian GPLVM)
│   ├── 12_caso_unico_comparacao.ipynb     (estudo de caso: tabelas e figuras dos três)
│   ├── 13_caso_unico_projecao.ipynb       (estudo de caso: projeção sobre todo o teste)
│   ├── análise_seleção.ipynb              (exploração, fora da sequência)
│   └── usgs_streamflow.ipynb              (exploração da API, fora da sequência)
├── references/
│   ├── Referencias.md                                      (resumo: cada referência e o uso dela)
│   ├── Consideracoes_anomalias.md
│   ├── Formato dos dados caso univariado e multivariado.md
│   └── Relatório técnico GPs para séries com faltantes e anomalias.md
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── caso_unico.py
│   ├── caso_unico_figuras.py
│   ├── caso_unico_modelos.py
│   ├── catalog.py
│   ├── config.py
│   ├── download.py
│   ├── evaluation.py
│   ├── forecast.py
│   ├── gplvm3/
│   ├── main.py
│   ├── model1_gp.py
│   ├── model2_rgp.py
│   ├── model_data.py
│   ├── model_exports.py
│   ├── model_inputs.py
│   ├── plots.py
│   └── processing.py
└── .venv/  (ambiente local, não versionado)
```

## Organização dos principais arquivos

### Dados

Os dados locais e processados ficam em `data/`:

- `data/usgs/raw/parquets/`: tudo o que o download gera. O catálogo e os locais Stream ficam em cache; cada série diária fica em `daily_<parâmetro>_<estatística>_<início>_<fim>/<time_series_id>.parquet`, e as séries escolhidas ficam listadas em `..._selected.csv`;
- `data/usgs/raw/backup/`: arquivos do download antigo (período 2010–2024, um arquivo por lote com hash no nome, como `daily_00060_00003_2010-01-01_2024-12-31_0d85f2e0eb25.parquet`). Não são usados pelo fluxo atual;
- `data/usgs/processed/`: tabelas e arquivos processados, como `stations_full.parquet`, `catalog_stations.csv` e os pares NLDI;
- `data/usgs/interim/`: diretório reservado para intermediários e arquivos de apoio (vazio, só com `.gitkeep`);
- `data/exports/`: a `serie` compartilhada e as entradas de cada modelo (veja [Do download à base dos modelos](#do-download-à-base-dos-modelos)).

### Notebooks

Os numerados seguem a [ordem de execução](#ordem-dos-notebooks); os sem número são de exploração.

- `notebooks/01_download.ipynb`: baixa os dados da API com `src/download.py` (catálogo, locais Stream, seleção e séries diárias) e monta a tabela série × dia (`df_full`).;
- `notebooks/02_serie_modelos.ipynb`: monta a tabela compartilhada (`serie`) a partir dos arquivos do `01_download.ipynb`, salva uma única vez em `data/exports/` (com as configurações usadas) e faz as conferências da base: rótulos, anomalias por estado e bloco, cobertura e estações candidatas para o caso local;
- `notebooks/03_guia_bases_modelos.ipynb`: lê a `serie` salva e mostra a entrada de cada modelo por bloco (`X_train`, `Y_train`, `X_val`…), o formato da saída e o cálculo das métricas, com um modelo de referência simples;
- `notebooks/04_entradas_modelo1_gp.ipynb`: lê a `serie` salva, escolhe a estação do caso local e gera e salva a entrada do Modelo 1 (GP Student-t) em `data/exports/<NOME>/modelo1_gp/`. Não ajusta o modelo;
- `notebooks/05_entradas_modelo2_rgp.ipynb`: o mesmo para o Modelo 2 (RGP-t), em `.../modelo2_rgp/`;
- `notebooks/06_entradas_modelo3_gplvm.ipynb`: o mesmo para o Modelo 3 (Bayesian GPLVM), com as janelas, em `.../modelo3_gplvm/`;
- `notebooks/07_modelo1_gp.ipynb`: Modelo 1 em todas as etapas (funções em `src/model1_gp.py`): uma estação, forecast contínuo, seleção nas estações de desenvolvimento e rodada final;
- `notebooks/08_caso_unico_descritiva.ipynb`: análise descritiva da estação do estudo de caso (tabela por bloco, perfil sazonal, diferenças diárias, autocorrelação, dias faltantes e rotulados), sem modelos;
- `notebooks/09_caso_unico_modelo1.ipynb`, `10_caso_unico_modelo2.ipynb` e `11_caso_unico_modelo3.ipynb`: estudo de caso numa estação, um notebook por modelo, com o protocolo comum de `src/caso_unico.py` (veja [`docs/caso_unico.md`](docs/caso_unico.md));
- `notebooks/12_caso_unico_comparacao.ipynb`: tabelas e figuras dos três modelos do estudo de caso, lado a lado, e as figuras de resultados do artigo; lê as saídas gravadas;
- `notebooks/13_caso_unico_projecao.ipynb`: projeção única de cada modelo sobre todo o teste, a partir do fim da calibração, com um fator conformal único tirado da calibração; usa os modelos gravados (`modelo.pt`);
- `notebooks/usgs_streamflow.ipynb`: notebook original de consulta à API, com a exploração do esquema e do catálogo. O download dele virou o `src/download.py`;
- `notebooks/análise_seleção.ipynb`: análise dos arquivos que já estão em `data/`.

Nenhum notebook a partir do `02` consulta a API.

### Referências

A pasta `references/` guarda os documentos de planejamento, de onde saíram as decisões de `src/model_data.py`, `src/model_inputs.py` e `src/evaluation.py`. O código não lê esses arquivos.

- `Relatório técnico GPs para séries com faltantes e anomalias.md`: descreve o problema (faltantes, sazonalidade, picos anômalos e dependência temporal), os três modelos (GP Student-t, RGP-t e Bayesian GPLVM), a divisão do trabalho por pessoa, a implementação prevista com GPyTorch/BoTorch e as limitações;
- `Formato dos dados caso univariado e multivariado.md`: define o formato da base comum e da saída dos modelos nos casos univariado e multivariado, como cada modelo lê os dados, os rótulos de anomalia a partir dos códigos de qualidade e o que entra no treino e na avaliação;
- `Consideracoes_anomalias.md`: por que poucas estações têm anomalias rotuladas fora do treino, o que testamos para contornar isso, o risco de vazamento de cada opção e onde mudar estados e filtros;
- `Referencias.md`: tabela das referências por tema (base comum, cada modelo, avaliação), com o uso de cada uma. Os artigos e livros não estão no repositório, por direitos autorais.

Os exemplos desses documentos usam séries horárias e `serie.csv`. O projeto usa dados diários em Parquet; se houver diferença, vale este README e o código.

### Módulos Python

- `src/config.py`: define as rotas do projeto e as configurações padrão da API, além de ler variáveis do arquivo `.env` no diretório raiz;
- `src/api.py`: cliente para a API OGC da USGS, com paginação, envio da chave (`X-Api-Key`) e nova tentativa em erros temporários (429, 5xx);
- `src/download.py`: pipeline de download (`DownloadConfig`, `run_pipeline`, `load_daily`). Repete as etapas do `usgs_streamflow.ipynb`, mas grava cada série assim que o lote dela termina, pula o que já está em disco e registra os lotes que falharam;
- `src/catalog.py`: carrega, valida e indexa CSV e Parquet (`load_dataset`, `build_dataset_index`, `export_dataset`). Também guarda os leitores do formato antigo (`stations_full.parquet` e um arquivo por lote em `data/usgs/raw/`), que o fluxo atual não usa;
- `src/processing.py`: transforma observações em tabela analítica por estação, calcula sumários de cobertura e completa o calendário diário sem imputar valores;
- `src/model_data.py`: monta a tabela de modelagem (rótulos, splits, seleção de estações, pontos escondidos e normalização);
- `src/model_inputs.py`: converte a tabela na entrada de cada modelo (`gp_inputs`, `rgp_inputs`, `gplvm_inputs`), sem NaN. Também monta a sazonalidade (`seasonal_features`, `add_seasonal_channels` para o RGP-t) e a sequência completa de janelas do GPLVM para o forecast (`gplvm_sequence`);
- `src/model_exports.py`: salva e lê a entrada de cada modelo em Parquet, em `data/exports/<NOME>/<modelo>/` (`gp_table`, `rgp_table`, `gplvm_table`, `save_inputs`, `load_inputs`), e a converte de volta nos arrays (`gp_arrays`, `rgp_arrays`, `gplvm_arrays`, que devolvem o mesmo que as funções de `src/model_inputs.py`). `gp_global_arrays` monta a entrada do GP com várias estações juntas (`X = [t, índice da estação]`), para um GP global; `gplvm_sequence_table`/`gplvm_sequence_arrays` salvam e leem a sequência de janelas do GPLVM;
- `src/forecast.py`: tarefa de forecast comum: `ForecastConfig` (horizontes e espaçamento das origens, ajustáveis), `forecast_origins`, `forecast_targets`, entradas cortadas na origem (`gp_forecast_inputs`, `gp_global_forecast_inputs`, `rgp_forecast_inputs`, `gplvm_forecast_inputs`) e linhas de base (`persistence_forecast`, `climatology_forecast`);
- `src/evaluation.py`: confere o formato da saída dos modelos e calcula as métricas de reconstrução, conformal e detecção de anomalias (`add_alerts` gera a coluna `alerta`), e as de forecast por horizonte (`forecast_metrics`, `forecast_conformal_factors`, `apply_forecast_conformal`);
- `src/model1_gp.py`: Modelo 1 (GP esparso com ruído Student-t): kernel, Etapa A (`fit_stage_a`), Etapa B (`refit_q`), `predict`, `run_block` e `run_forecast`;
- `src/model2_rgp.py`: Modelo 2 (RGP-t), de autoria do Murilo;
- `src/gplvm3/`: Modelo 3 (Bayesian GPLVM), de autoria da Kaylany, com README próprio;
- `src/caso_unico.py` e `src/caso_unico_modelos.py`: o protocolo do estudo de caso numa estação e os três modelos no formato comum (`ajustar`, `reconstruir`, `prever`);
- `src/caso_unico_figuras.py`: figuras do estudo de caso;
- `src/plots.py`: gera gráficos de série temporal por estação;
- `src/main.py`: a partir dos arquivos gerados pelo download, monta a tabela de observações (`build_observation_table`), o resumo por estação (`build_analysis_dataset`) e a tabela de modelagem (`build_model_dataset`). Por padrão, usa o período, o parâmetro e a estatística de `src/config.py` (`.env`); para outros valores, passe `config=DownloadConfig(...)`.

## Ordem dos notebooks

```text
01_download  →  02_serie_modelos  →  03_guia_bases_modelos
                       │
                       ├→  04_entradas_modelo1_gp     →  07_modelo1_gp
                       ├→  05_entradas_modelo2_rgp
                       ├→  06_entradas_modelo3_gplvm
                       │
                       └→  08 a 13: estudo de caso na USGS-11224000
```

| Ordem | Notebook                                                                                           | Entrada                       | Saída                                                                                                 | Quando rodar                                                                                 |
| ----- | -------------------------------------------------------------------------------------------------- | ----------------------------- | ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| 1     | `01_download.ipynb`                                                                                | API da USGS (chave no `.env`) | um Parquet por série em `data/usgs/raw/parquets/` e a lista `..._selected.csv`                        | uma vez, ou ao mudar período ou estados; se cair, rode de novo e ele continua                |
| 2     | `02_serie_modelos.ipynb`                                                                           | arquivos do `01`              | `serie`, `stats` e `config` em `data/exports/`                                                        | uma vez por configuração da base; ao mudar `SelectionConfig` ou `SplitConfig`, troque `NOME` |
| 3     | `03_guia_bases_modelos.ipynb`                                                                      | `serie` salva pelo `02`       | nada (guia)                                                                                           | para consultar como montar entradas, saídas, métricas e a tarefa de forecast (seção 7)       |
| 4–6   | `04_entradas_modelo1_gp.ipynb`, `05_entradas_modelo2_rgp.ipynb`, `06_entradas_modelo3_gplvm.ipynb` | `serie` salva pelo `02`       | entrada de cada modelo em `data/exports/<NOME>/<modelo>/` (Parquet + `config.json`)                   | uma vez por base, depois do `02`; independentes entre si                                     |
| 7     | `07_modelo1_gp.ipynb`                                                                              | entrada salva pelo `04`       | reconstrução, escores e alertas, forecast por horizonte e métricas do Modelo 1                        | ao ajustar o Modelo 1                                                                        |
| 8–13  | `08_caso_unico_descritiva.ipynb` a `13_caso_unico_projecao.ipynb`                                  | `serie` salva pelo `02`       | resultados do estudo de caso em `data/exports/<NOME>/caso_unico/` e figuras em `docs/artigo/figuras/` | em ordem; o `12` e o `13` leem o que o `09`, o `10` e o `11` gravam                          |

Os notebooks `04`–`06` só preparam os dados: não ajustam nenhum modelo. O ajuste, a previsão e as métricas ficam no `07` e nos notebooks do estudo de caso.

A `serie` tem um notebook só para ela porque os três modelos precisam ser avaliados nas mesmas estações, nos mesmos dias escondidos e com a mesma normalização. Os dias escondidos mudam se a `serie` for montada de novo com outra seleção de estações (veja [Uma `serie` para todos os modelos](#uma-serie-para-todos-os-modelos)). Por isso ela é montada e salva uma única vez no `02`, e todos os outros notebooks só leem o arquivo, com o mesmo `NOME`. O `02` guarda as configurações num `_config.json` ao lado da tabela e para com erro se alguém tentar gravar outra configuração com o mesmo `NOME`.

Pelo mesmo motivo, a entrada de cada modelo é gerada uma vez (`04`–`06`) e salva numa pasta com o nome da `serie` que a originou. Cada pasta tem um `config.json` com as escolhas usadas (estações, estação local, janela…). Se alguém tentar salvar outras escolhas por cima, o notebook para com erro.

## Fluxo atual do projeto

1. Download (`notebooks/01_download.ipynb` → `src/download.py`): consulta o catálogo de séries e os locais do tipo Stream, seleciona uma série por estação conforme `DownloadConfig.states` e baixa as séries diárias. A seleção fica em `..._selected.csv` e cada série em um Parquet em `data/usgs/raw/parquets/`. A configuração documentada baixa California, Montana e Minnesota; se os estados ou arquivos locais forem outros, o escopo também muda.
2. Análise das observações (`notebooks/análise_seleção.ipynb` → `build_analysis_dataset`): lê a seleção e os Parquets locais, associa cada série à sua estação e resume a cobertura. `df_analysis` contém as observações existentes; não cria linhas para dias sem registro.
3. Calendário diário completo (`complete_daily_calendar`, em `src/processing.py`): quando aplicado a `df_analysis`, cria uma linha para cada dia do período configurado para cada estação que já está nesse DataFrame. Dias sem observação recebem `NaN`. As estações vêm da seleção carregada antes; a função não consulta a API. Também é chamada por `build_model_dataset`, no `notebooks/02_serie_modelos.ipynb`.
4. Tabela de modelagem (`notebooks/02_serie_modelos.ipynb` → `src/model_data.py`): cria rótulos, splits cronológicos, seleção de estações pelo treino, pontos escondidos e normalização, e salva a `serie` em `data/exports/`.
5. Entrada de cada modelo (`src/model_inputs.py`, `src/model_exports.py`): guia no `notebooks/03_guia_bases_modelos.ipynb`; geradas e salvas nos `notebooks/04_entradas_modelo1_gp.ipynb`, `05_entradas_modelo2_rgp.ipynb` e `06_entradas_modelo3_gplvm.ipynb`.
6. Modelos e métricas (`src/evaluation.py`): no `07_modelo1_gp.ipynb`, que lê a entrada salva, e nos notebooks `09` a `13`, que partem da `serie`.

As saídas salvas no `análise_seleção.ipynb` podem ser de uma execução anterior, com período e seleção de estações diferentes. Para conferir os dados em uso, veja `USGS.date_start`/`USGS.date_end` e a coluna de estado do `..._selected.csv`, e rode o notebook de novo se algo tiver mudado.

O código mantém as ausências como `NaN`, sem preencher nem interpolar. Assim dá para distinguir:

- vazão zero válida;
- data sem linha retornada pela API;
- linha retornada sem valor numérico utilizável.

Na tabela de modelagem, "mascarar" um valor significa escondê-lo dos modelos (`visivel = 0`) sem apagá-lo: o valor verdadeiro continua em `y_bruto` para a avaliação. É diferente de um faltante real (`observado = 0`), em que não existe valor.

## Configuração do ambiente

### Instalação

No Windows, a partir da raiz do repositório:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Variáveis de ambiente

O `src/config.py` carrega um `.env` na raiz do projeto, se existir. As variáveis são:

- `USGS_API_KEY` (recomendada: sem chave, o limite de requisições por hora é baixo e o erro 429 é frequente)
- `USGS_API_VERSION` (padrão: `v0`)
- `USGS_DATE_START` (padrão: `2010-01-01`)
- `USGS_DATE_END` (padrão: `2025-12-31`)
- `USGS_PARAMETER_CODE` (padrão: `00060`)
- `USGS_STATISTIC_ID` (padrão: `00003`)

O `.env` fica na raiz do projeto, não é versionado (está no `.gitignore`) e tem uma variável por linha, sem aspas:

```
USGS_API_KEY=sua_chave_de_40_caracteres
```

A chave é gratuita: https://api.waterdata.usgs.gov/signup/. O `.env` é lido quando o pacote `src` é importado; depois de alterá-lo, reinicie o kernel do notebook. Nunca escreva a chave dentro de um notebook, porque os `.ipynb` são versionados.

As datas do `.env` (ou os padrões de `src/config.py`) definem quais arquivos `build_model_dataset` e `build_analysis_dataset` leem. O download usa as datas passadas em `DownloadConfig`, no `01_download.ipynb`. Se mudar o período, mude nos dois lugares.

## Do download à base dos modelos

Passo a passo para baixar os dados da API e gerar a `serie` usada pelos três modelos. Antes, configure o ambiente e a chave (seção anterior).

### Passo 1: baixar os dados (`notebooks/01_download.ipynb`)

Célula 1, caminho do projeto (rodar sempre que reiniciar o kernel):

```python
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))
```

Célula 2, parâmetros e download:

```python
from src.download import DownloadConfig, run_pipeline, load_daily

cfg = DownloadConfig(
    date_start="2010-01-01",
    date_end="2025-12-31",
    parameter_code="00060",        # vazão (discharge), ft3/s
    statistic_id="00003",          # média diária
    states=("California", "Montana", "Minnesota"),  # None = todos os estados
    use_top_state=False,           # True = só o estado com mais estações (ignora a lista acima)
    require_full_coverage=False,   # True = só séries cujo registro cobre o período inteiro
    all_columns=True,              # True = todas as colunas que a API oferece
    max_sites=None,                # None = todas as estações dos estados
    seed=42,                       # semente do sorteio, usada quando há max_sites
    batch_size=8,                  # séries por requisição
)
selected, summary = run_pipeline(cfg)
```

`run_pipeline` faz, em ordem:

1. lê o esquema da API e escolhe os nomes de campo da versão (`begin_utc`/`end_utc` etc.);
2. baixa o catálogo de séries de vazão média diária (`time-series-metadata`), com cache em `catalog_timeseries.parquet`;
3. marca a cobertura de cada série (`overlaps`: toca o período; `full_coverage`: cobre o período inteiro, com 1 dia de tolerância);
4. busca os locais do tipo Stream (`site_type_code = ST`) de cada estado, com cache em `sites_ST_<estado>_all.parquet`, e mantém só as séries desses locais;
5. escolhe uma série por estação (a `primary` e, no empate, a de início mais antigo) e, se houver `max_sites`, sorteia as estações com `seed`. A lista vai para `..._selected.csv`;
6. baixa as séries pendentes em lotes de `batch_size` e grava cada série no próprio arquivo assim que o lote termina. Em cada lote, confere se vieram séries não pedidas e datas fora do período; se o lote passar de 50.000 linhas, é dividido ao meio.

Se cair (rede, erro 429, kernel reiniciado ou Ctrl+C): rode a Célula 2 de novo. O que já está em disco é pulado e só as séries pendentes são baixadas. Um lote que falha é registrado e pulado; a execução para depois de 5 falhas seguidas (`max_consecutive_failures`).

Célula 3, conferir se terminou:

```python
print(f"{len(summary['pending'])} séries pendentes | {len(summary['failures'])} lotes com falha")
```

Repita a Célula 2 até `pending` zerar. Séries para as quais a API não devolve dados no período ficam salvas como arquivo vazio e não são consultadas de novo.

Célula 4 (opcional), juntar as séries: `daily = load_daily(cfg, selected["time_series_id"])` devolve todas as observações num só DataFrame (o mesmo `daily` do notebook antigo). A partir dele, o `01_download.ipynb` monta e salva o `df_full` (uma linha por série e dia, com metadados da estação e vazão em m³/s).

Cada arquivo de série tem uma linha por dia com valor (dias sem valor não têm linha) e as colunas `time_series_id`, `monitoring_location_id`, `parameter_code`, `statistic_id`, `unit_of_measure`, `approval_status`, `qualifier`, `last_modified`, `time_api`, `date` e `value_cfs`.

Para trocar de estados, rode de novo com outra lista em `states`: as séries já baixadas são reaproveitadas, e o `..._selected.csv` passa a listar a nova seleção. Baixar a rede inteira (`states=None`, `use_top_state=False`) significa milhares de estações e mais de mil lotes, o que leva horas.

### Passo 2: montar e salvar a `serie` (`notebooks/02_serie_modelos.ipynb`)

Reinicie o kernel e rode o notebook em ordem. As configurações ficam na seção 2:

```python
SELECAO = SelectionConfig(n_sensors=200, min_completeness=0.95, max_zero_frac=0.05, candidates=None, seed=42)
SPLITS = SplitConfig(fracs=(0.60, 0.15, 0.10, 0.15), hidden_frac=0.10, hidden_block_len=1, seed=42)
NOME = "serie_2010_2025_200est"
```

Na primeira execução, a seção 3 chama `build_model_dataset(SELECAO, SPLITS)` e salva em `data/exports/` três arquivos: `<NOME>.parquet` (a `serie`), `<NOME>_stats.csv` (média e desvio por estação, que desfazem a normalização) e `<NOME>_config.json` (as configurações usadas). Nas execuções seguintes, lê os arquivos do disco; se as configurações forem diferentes das salvas, para com erro. Para gerar uma base com outras configurações, troque `NOME`.

`build_model_dataset` lê a lista `..._selected.csv` e as séries do período de `src/config.py`, monta uma linha por estação e dia (com `NaN` nos faltantes, sem imputação) e depois cria rótulos, blocos, seleção de estações, pontos escondidos e normalização. Para ler outro período ou outra pasta, passe `config=DownloadConfig(date_start=..., date_end=..., out_dir=...)`.

A seção 4 faz as conferências da base:

- `split_summary(serie)`: por bloco, o período, os dias visíveis, os escondidos, as anomalias e os provisórios. Confira se `validacao`, `calibracao` e `teste` têm anomalias: sem elas, as métricas de detecção ficam vazias (veja [Anomalias fora do treino](#anomalias-fora-do-treino));
- os qualificadores reais e quais viram anomalia;
- as anomalias por estado e bloco;
- a cobertura por estação e bloco (veja [Cobertura fora do treino](#cobertura-fora-do-treino));
- as estações candidatas para o caso local (veja [Avaliar a detecção numa estação](#avaliar-a-detecção-numa-estação-caso-local)).

### Passo 3: gerar e salvar a entrada de cada modelo (`04`, `05` e `06`)

Os três notebooks leem a `serie` salva no Passo 2, com o mesmo `NOME`:

```python
from src.config import EXPORT_ROOT

NOME = "serie_2010_2025_200est"
serie = pd.read_parquet(EXPORT_ROOT / f"{NOME}.parquet")
stats = pd.read_csv(EXPORT_ROOT / f"{NOME}_stats.csv", index_col="sensor_id")   # para voltar a ft³/s
```

Cada um monta a entrada do seu modelo a partir da mesma `serie`, com as 200 estações:

| Modelo             | Notebook                          | Função                            | Como lê a `serie`                                                                                                 | Arquivo salvo                                                                                                               |
| ------------------ | --------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| 1. GP Student-t    | `04_entradas_modelo1_gp.ipynb`    | `gp_inputs(serie, sensor_id)`     | pares (dia, vazão) de uma estação, sem NaN                                                                        | `modelo1_gp/entradas.parquet`: uma linha por (estação, dia), com `ajuste`, `visivel` e `escondido_aval`                     |
| 2. RGP-t           | `05_entradas_modelo2_rgp.ipynb`   | `rgp_inputs(serie)`               | todas as estações como sequências completas `(S, T)`, com 0 nos dias sem valor e uma máscara                      | `modelo2_rgp/entradas.parquet`: uma linha por (estação, dia), com `y_entrada`, `visivel`, `escondido_aval` e `y_true`       |
| 3. Bayesian GPLVM  | `06_entradas_modelo3_gplvm.ipynb` | `gplvm_inputs(serie, window=7)`   | janelas de 7 dias de cada estação, montadas dentro de cada bloco, também com máscara                              | `modelo3_gplvm/janelas.parquet`: uma linha por janela, com `t_k`, `y_k`, `mask_k`, `true_k` e `hidden_k`                    |
| 3. GPLVM, forecast | `06_entradas_modelo3_gplvm.ipynb` | `gplvm_sequence(serie, window=7)` | sequência completa de janelas de cada estação, em ordem, numa grade de calendário comum (para a dinâmica latente) | `modelo3_gplvm_dinamica/sequencia.parquet`: uma linha por (estação, janela), com `janela`, `t_inicio`, `split` e as células |

Os arquivos ficam em `data/exports/<NOME>/`, ao lado de um `config.json` com as escolhas usadas (estações, estação local do GP, janela do GPLVM). Os rótulos de anomalia não vão para esses arquivos: ficam na `serie`, que é o que a avaliação lê. Os três notebooks são independentes entre si. Cada um também mostra a entrada do forecast numa origem de exemplo; o do RGP-t mostra a sazonalidade na entrada (`add_seasonal_channels`), calculada a partir das datas, sem arquivo próprio.

O `03_guia_bases_modelos.ipynb` mostra as três funções em uso, o formato da saída e as métricas. Os detalhes de cada uma estão em [Como cada modelo lê a tabela](#como-cada-modelo-lê-a-tabela).

### Passo 4: ler a entrada no notebook do modelo

O notebook do modelo lê a entrada salva e a converte nos arrays. As funções `gp_arrays`, `rgp_arrays` e `gplvm_arrays` devolvem o mesmo que `gp_inputs`, `rgp_inputs` e `gplvm_inputs`:

```python
from src.model_exports import (load_inputs, gp_arrays, gp_global_arrays, rgp_arrays, gplvm_arrays,
                               gplvm_sequence_arrays)

# Modelo 1, local: uma estação por vez
entradas, cfg = load_inputs("serie_2010_2025_200est", "modelo1_gp")
gp = gp_arrays(entradas, cfg["estacao_local"])            # ou qualquer estação de cfg["estacoes"]

# Modelo 1, global: várias estações juntas, X = [t, índice da estação]
gp_g = gp_global_arrays(entradas, cfg["estacoes"])        # ou uma lista menor (ex.: vizinhas)
X_train, Y_train = gp_g["X_train"], gp_g["y_train"]       # gp_g["sensors"]: índice -> sensor_id

# Modelo 2: todas as estações
entradas, cfg = load_inputs("serie_2010_2025_200est", "modelo2_rgp")
rgp = rgp_arrays(entradas)                                # rgp["rnn_in"]: (S, T, 2)

# Modelo 3: janelas
entradas, cfg = load_inputs("serie_2010_2025_200est", "modelo3_gplvm")
gl = gplvm_arrays(entradas)                               # select_split(gl, "treino"), ...

# Modelo 3, forecast: sequência de janelas
sequencia, cfg = load_inputs("serie_2010_2025_200est", "modelo3_gplvm_dinamica")
seq = gplvm_sequence_arrays(sequencia)                   # Y, mask: (S, K, janela); split, sazonal: por janela
```

No forecast, use em cada origem só a entrada cortada nela. O `rnn_in` do RGP-t, por exemplo, tem a sequência inteira, inclusive o futuro.

```python
from src.forecast import (ForecastConfig, forecast_origins, forecast_targets, gp_forecast_inputs,
                          rgp_forecast_inputs, gplvm_forecast_inputs)
from src.model_inputs import add_seasonal_channels

FORECAST = ForecastConfig()                               # padrão: horizons=(1, 7, 30), origin_step=30
alvos = forecast_targets(serie, FORECAST)                 # uma linha por (estação, origem, h); y só para as métricas
for origem in forecast_origins(serie, FORECAST)["origem"]:
    gp_f = gp_forecast_inputs(entradas_gp, sid, origem, FORECAST.horizons)     # Modelo 1
    rgp_f = rgp_forecast_inputs(add_seasonal_channels(rgp, serie), origem, FORECAST.horizons)   # Modelo 2
    gl_f = gplvm_forecast_inputs(seq, origem, FORECAST.horizons)               # Modelo 3
```

Para usar menos estações, filtre `entradas` antes de converter (por exemplo, `entradas[entradas["sensor_id"].isin(lista)]`). A avaliação continua usando a `serie` e as funções de `src/evaluation.py`.

As três entradas já têm as 200 estações. O RGP-t e o GPLVM são globais. O GP pode ser local (`gp_arrays`, uma estação por vez) ou global (`gp_global_arrays`), lendo o mesmo `entradas.parquet`. No global, cada linha de `X` é `[t, índice da estação]`, e `sensors` traduz o índice de volta para o `sensor_id` na hora de devolver a saída. Com as 200 estações são cerca de 700 mil pontos de treino, então o GP global precisa ser variacional esparso (pontos de indução, `IndexKernel` de posto baixo) ou usar um subconjunto de estações. Os dias escondidos são os mesmos no local e no global.

### Onde mudar cada coisa

| O que                                                                               | Onde                                                                                                                 |
| ----------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Período, estados, cobertura, número de estações baixadas                            | `DownloadConfig`, no `01_download.ipynb`                                                                             |
| Estações que entram na `serie` (quantidade, completude, zeros, lista de candidatas) | `SelectionConfig`, no `02_serie_modelos.ipynb` (com outro `NOME`)                                                    |
| Proporção dos blocos, pontos escondidos, transformação                              | `SplitConfig`, no `02_serie_modelos.ipynb` (com outro `NOME`)                                                        |
| Qual base cada entrada usa                                                          | `NOME`, no início dos notebooks `04`–`06`                                                                            |
| Estação do caso local                                                               | `ESTACAO`, no `04_entradas_modelo1_gp.ipynb`                                                                         |
| Tamanho da janela e fração máxima sem valor do GPLVM                                | `JANELA` e `MAX_FALTANTE`, no `06_entradas_modelo3_gplvm.ipynb`                                                      |
| Horizontes do forecast e espaçamento das origens                                    | `ForecastConfig(horizons=..., origin_step=...)`, onde o forecast é feito (padrão da comparação: `(1, 7, 30)` e `30`) |
| Gerar de novo uma entrada com outras escolhas                                       | apagar a pasta `data/exports/<NOME>/<modelo>/` e rodar o notebook de novo                                            |
| Códigos que viram anomalia                                                          | `PROBLEM_QUALIFIERS`, em `src/model_data.py` (depois, gere a base de novo com outro `NOME`)                          |
| Chave da API                                                                        | `.env`                                                                                                               |

Se `n_sensors` passar do número de estações que atendem aos filtros, aparece o erro `Só N estações passam nos filtros; pedido: M`; N é o máximo possível.

## Outros usos

Todos leem os arquivos locais gerados pelo download; nenhum consulta a API.

### 1. Executar a análise local

Uma linha por estação e dia com valor (dias sem linha não são criados), mais um resumo de cobertura por estação. É o que o `análise_seleção.ipynb` usa.

```python
from src.main import build_analysis_dataset

observations, summary = build_analysis_dataset()
print(observations.head())
print(summary.head())
```

### 2. Carregar um conjunto de dados específico

```python
from src.catalog import load_dataset

df = load_dataset("data/usgs/raw/parquets/df_full_2010-01-01_2025-12-31.parquet")
print(df.head())
```

Lê qualquer CSV ou Parquet dentro de `data/`.

### 3. Gerar a tabela de modelagem fora do notebook

```python
from src.main import build_model_dataset, export_dataset, SelectionConfig, SplitConfig

serie, stats = build_model_dataset(SelectionConfig(n_sensors=200), SplitConfig())
export_dataset(serie, "serie_2010_2025.parquet")   # data/exports/, sem sobrescrever
```

`stats` (média e desvio por estação) desfaz a normalização: `y_bruto = expm1(y * std + mean)`. Para o caso univariado, use `SelectionConfig(n_sensors=1)`. Para restringir a estações vizinhas, passe `candidates=(...)` com IDs tirados, por exemplo, de `pares_nldi_*_150km.csv`.

### 4. Visualizar uma estação

```python
from src.main import build_observation_table
from src.plots import plot_station_series

observations = build_observation_table()
fig, ax = plot_station_series(observations, observations["monitoring_location_id"].iloc[0])
```

### Formato antigo

Os arquivos do download antigo (2010–2024, um arquivo por lote) estão em `data/usgs/raw/backup/`. O fluxo atual não os usa. Os leitores desse formato continuam em `src/catalog.py` (`load_station_selection`, `load_cached_daily_observations`), caso seja preciso consultá-los.

## Tabela de modelagem

`build_model_dataset` devolve uma tabela no formato longo: uma linha por (estação, dia), com o calendário completo do período. Exemplo ilustrativo da saída:

| sensor_id     | t    | data       | split     | y_bruto | y     | observado | escondido_aval | visivel | aprovacao   | qualificador  | anomalia |
| ------------- | ---- | ---------- | --------- | ------- | ----- | --------- | -------------- | ------- | ----------- | ------------- | -------- |
| USGS-11532500 | 0    | 2010-01-01 | treino    | 812.0   | 0.41  | 1         | 0              | 1       | Approved    |               | 0        |
| USGS-11532500 | 1    | 2010-01-02 | treino    | NaN     | NaN   | 0         | 0              | 0       |             |               | 0        |
| USGS-11532500 | 19   | 2010-01-20 | treino    | 2350.0  | 1.37  | 1         | 0              | 1       | Approved    | ESTIMATED;ICE | 1        |
| USGS-11532500 | 3339 | 2019-02-22 | validacao | 640.0   | 0.18  | 1         | **1**          | 0       | Approved    |               | 0        |
| USGS-11532500 | 4657 | 2022-10-02 | teste     | 95.3    | −1.22 | 1         | 0              | 1       | Provisional |               | 0        |
| USGS-11530500 | 0    | 2010-01-01 | treino    | 1540.0  | 0.33  | 1         | 0              | 1       | Approved    |               | 0        |

| Coluna           | Significado                                                                                                                                      |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sensor_id`      | estação (`monitoring_location_id`)                                                                                                               |
| `t`              | índice do dia dentro da estação (0, 1, 2, …); o mesmo `t` é o mesmo dia em todas as estações                                                     |
| `data`           | data do dia                                                                                                                                      |
| `split`          | bloco cronológico: `treino`, `validacao`, `calibracao` ou `teste`                                                                                |
| `y_bruto`        | vazão original em ft³/s (NaN quando não existe valor)                                                                                            |
| `y`              | `log1p(y_bruto)` padronizado por estação, com média e desvio só do treino                                                                        |
| `observado`      | 1 se existe valor; 0 se é faltante real                                                                                                          |
| `escondido_aval` | 1 se o valor existe mas foi escondido dos modelos para medir a reconstrução                                                                      |
| `visivel`        | 1 se o modelo pode usar o valor (`observado = 1` e `escondido_aval = 0`)                                                                         |
| `aprovacao`      | status de revisão da USGS: `Approved` (revisado) ou `Provisional` (ainda pode mudar); vazio sem valor                                            |
| `qualificador`   | qualificador original da USGS, por extenso e em maiúsculas (ex.: `ICE`, `EQUIP`, `ESTIMATED`); vazio quando não há; vários são separados por `;` |
| `anomalia`       | 1 se `qualificador` indica problema (`EQUIP`, `ICE`, `BACKWATER`, `MAINT…`, `FLOOD`); só para avaliação                                          |

### Uso de cada split

| Split        | Padrão                        | Uso                                                                           |
| ------------ | ----------------------------- | ----------------------------------------------------------------------------- |
| `treino`     | 60% (2010-01-01 → 2019-08-07) | ajustar os modelos (ELBO) e as estatísticas de normalização                   |
| `validacao`  | 15% (2019-08-08 → 2021-12-31) | objetivo da otimização Bayesiana: NLPD nos pontos escondidos                  |
| `calibracao` | 10% (2022-01-01 → 2023-08-07) | conformal prediction: quantil dos resíduos normalizados nos pontos escondidos |
| `teste`      | 15% (2023-08-08 → 2025-12-31) | métricas finais, usado uma única vez                                          |

As datas valem para o período 2010–2025 com as frações padrão; confira em `split_summary(serie)`.

Regras para os modelos:

- os modelos recebem apenas valores com `visivel = 1`; `aprovacao`, `qualificador` e `anomalia` nunca entram no treino;
- dias com código de problema entram no treino, porque são as anomalias que os modelos devem detectar;
- parâmetros (ELBO) usam só `treino`; hiperparâmetros externos (janela, dimensão latente, pontos de indução, ν) usam só `validacao`; o conformal usa só `calibracao`.

### O que entra no treino

- Filtro único para todos: `split == "treino"` e `visivel == 1`.
- Isso inclui todos os dias de treino com valor, inclusive os com código de problema (`EQUIP`, `ICE` etc.).
- Ficam de fora só os dias sem valor (NaN). No bloco de treino nada é escondido; a máscara (`escondido_aval`) só existe em `validacao`, `calibracao` e `teste`, com semente fixa (os mesmos dias em toda execução). Para desligá-la: `SplitConfig(hidden_frac=0)`.
- Nenhum NaN entra nos cálculos dos modelos (o GPyTorch não aceita NaN).

### Uma `serie` para todos os modelos

A mesma `serie` é a base dos três modelos. Cada um a lê de um jeito (`gp_inputs`, `rgp_inputs`, `gplvm_inputs`; veja abaixo), mas as estações, os dias escondidos, a normalização e os rótulos são os mesmos.

A `serie` deve ser montada uma vez só. Os dias escondidos são sorteados por um único gerador aleatório que percorre as estações em sequência (`hide_evaluation_points`, em `src/model_data.py`). Se a `serie` for montada de novo com outra seleção (outro `n_sensors`, `seed` ou `candidates`), os dias escondidos de uma mesma estação mudam, e os modelos deixam de ser avaliados nos mesmos pontos. Filtrar uma `serie` já salva não tem esse problema.

Por isso a montagem fica só no `02_serie_modelos.ipynb`, que salva a `serie`, o `stats` e as configurações em `data/exports/` (cerca de 10 MB com 200 estações) e para com erro se as configurações mudarem sem troca de `NOME`. Os notebooks `04`–`06` só leem o arquivo (código no [Passo 3](#passo-3-gerar-e-salvar-a-entrada-de-cada-modelo-04-05-e-06)).

Para usar menos estações, basta filtrar:

- Uma estação (GP local): `gp_inputs(serie, sensor_id=...)` já filtra por dentro.
- Um subconjunto (por exemplo, estações vizinhas para um GP multitarefa, ou menos estações para aliviar o RGP-t e o GPLVM, que recebem todas juntas): `serie[serie["sensor_id"].isin(lista)]`, antes de chamar `rgp_inputs` ou `gplvm_inputs`.
- Todas (GP multitarefa, RGP-t, GPLVM): a `serie` inteira.

### Cobertura fora do treino

Os filtros de seleção (`min_completeness`, `max_zero_frac`) só olham o treino, para não usar o futuro. Por isso uma estação pode estar completa no treino e quase vazia depois. Com os dados atuais, 8 das 200 estações têm menos de 50% de dias visíveis em algum bloco, e 3 não têm nenhum dia escondido no teste. Nessas estações, a avaliação da reconstrução fica limitada ou impossível. Fora do treino, cerca de 90% de dias visíveis é o máximo esperado, porque 10% são escondidos de propósito.

```python
ordem = ["treino", "validacao", "calibracao", "teste"]
por_bloco = (serie.groupby(["sensor_id", "split"])
             .agg(dias=("t", "size"), visiveis=("visivel", "sum"),
                  escondidos=("escondido_aval", "sum"), anomalias=("anomalia", "sum")))
cobertura = (por_bloco["visiveis"] / por_bloco["dias"]).unstack()[ordem].round(2)
escondidos = por_bloco["escondidos"].unstack()[ordem]
problemas = cobertura[(cobertura < 0.5).any(axis=1) | (escondidos["teste"] == 0)]
```

Essas estações podem ficar, com a limitação escrita no texto, ou sair da análise. Se saírem pela cobertura do teste, é preciso dizer que o critério usou o período de teste.

### Como cada modelo lê a tabela

**Modelo 1, GP Student-t:** pares (tempo, valor), sem NaN. O GP prevê depois em qualquer `t`, inclusive nos dias faltantes.

```python
tr = serie[(serie.sensor_id == sid) & (serie.split == "treino") & (serie.visivel == 1)]
t_train = torch.tensor(tr["t"].values, dtype=torch.float32)
y_train = torch.tensor(tr["y"].values, dtype=torch.float32)
t_all = torch.tensor(serie.loc[serie.sensor_id == sid, "t"].values, dtype=torch.float32)  # prediction
```

Com várias estações: um GP por estação (laço sobre `sensor_id`).

**Modelo 2, RGP-t:** sequência completa e ordenada, porque a ordem dos dias importa. Dias sem valor visível viram 0 e a máscara manda o modelo ignorá-los.

```python
y_vis = serie.assign(y=serie["y"].where(serie["visivel"] == 1, 0.0))              # hides NaN and masked days
wide_y = y_vis.pivot(index="sensor_id", columns="t", values="y")                  # (S, T)
wide_m = serie.pivot(index="sensor_id", columns="t", values="visivel").fillna(0)   # (S, T)
rnn_in = torch.stack([torch.tensor(wide_y.values), torch.tensor(wide_m.values)], dim=-1).float()  # (S, T, 2)
```

As estações entram como um lote; o ELBO usa só os termos com máscara 1 e só os dias do treino.

**Modelo 3, Bayesian GPLVM:** janelas (por exemplo, semanais: 7 dias) de cada estação, empilhadas. Células sem valor visível viram 0 e a máscara as exclui da verossimilhança.

```python
Y    : (n_janelas, 7)   # values of y, NaN -> 0
mask : (n_janelas, 7)   # column visivel
sensor_id, t_idx        # station and day of each cell, to map results back to the table
```

As janelas são montadas dentro de cada split (nunca atravessando dois blocos). Janelas com mais de 50% sem valor são descartadas.

### Obter `X_train`, `Y_train`, `X_val`, `Y_val`… em cada modelo

`Y_val` (e de teste) com os valores verdadeiros dos dias escondidos é só para avaliar: nunca entra no ajuste.

```python
from src.model_inputs import gp_inputs, rgp_inputs, gplvm_inputs, select_split

# Modelo 1: GP Student-t (uma estação por vez; X = tempo t)
gp = gp_inputs(serie, sensor_id=sid)
X_train, Y_train = gp["t_train"], gp["y_train"]                      # ajuste
va, te = gp["splits"]["validacao"], gp["splits"]["teste"]
X_val_ctx, Y_val_ctx = va["t_visible"], va["y_visible"]              # contexto visível (pode ser lido)
X_val, Y_val = va["t_hidden"], va["y_hidden"]                        # reconstrução: prever X_val, comparar com Y_val
X_test, Y_test = te["t_hidden"], te["y_hidden"]
X_test_score = te["t_all"]                                           # dias que recebem escore de anomalia

# Modelo 2: RGP-t (todas as estações; X = sequência inteira, as máscaras escolhem o bloco)
rgp = rgp_inputs(serie)
X = rgp["rnn_in"]                                                    # (S, T, 2), igual para todos os blocos
Y = rgp["y"]                                                         # (S, T), 0 onde não há valor visível
M_train = rgp["fit_mask"]                                            # dias que entram no ELBO
M_val, M_test = rgp["eval_masks"]["validacao"], rgp["eval_masks"]["teste"]  # dias escondidos
Y_true = rgp["y_true"]                                               # valores verdadeiros (avaliação): Y_true[M_val == 1]

# Modelo 3: Bayesian GPLVM (não supervisionado: só Y; X é latente e aprendido)
gl = gplvm_inputs(serie, window=7)
tr, va, te = (select_split(gl, b) for b in ("treino", "validacao", "teste"))
Y_train, M_train = tr["Y"], tr["mask"]                               # ajuste
Y_val, M_val = va["Y"], va["mask"]                                   # inferir q(X) e calcular o escore
Y_val_true, H_val = va["Y_true"], va["hidden"]                       # reconstrução nas células com H_val == 1
```

### Entrada por bloco

| Bloco                              | Modelo faz                                                                                | Função de apoio                                                                                                      |
| ---------------------------------- | ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `treino`                           | ajusta os parâmetros só com dias visíveis                                                 | GP: `t_train`/`y_train`; RGP: `fit_mask`; GPLVM: `select_split(gl, "treino")`                                        |
| `validacao`, `calibracao`, `teste` | prevê com parâmetros congelados; pode ler dias visíveis como entrada, nunca os escondidos | GP: `splits[bloco]` + `t_context`; RGP: `split_masks[bloco]` e `eval_masks[bloco]`; GPLVM: `select_split(gl, bloco)` |

### Vazão zero × o 0 de preenchimento

O 0 colocado nas lacunas (RGP e GPLVM) está na escala de `y`, não na escala da vazão. Uma vazão zero medida vira `y = (log1p(0) − média) / desvio`, um valor negativo e grande, com `visivel = 1`: é uma observação real e entra no modelo. O 0 de preenchimento tem `visivel = 0` e é ignorado. A máscara é que separa os dois casos. O filtro `max_zero_frac` exclui rios intermitentes; nas estações que sobram, dias de vazão zero tendem a receber escore alto e devem ser conferidos (qualificadores `Zfl`/`Dry`).

### Saída dos modelos (detecção de anomalias)

Os três modelos entregam a mesma tabela, uma linha por (estação, dia):

| sensor_id     | data       | split | media | q025  | q975 | escore | alerta |
| ------------- | ---------- | ----- | ----- | ----- | ---- | ------ | ------ |
| USGS-11532500 | 2023-01-10 | teste | 0.42  | −0.30 | 1.15 | 0.9    | 0      |
| USGS-11532500 | 2023-01-11 | teste | 0.45  | −0.28 | 1.18 | 7.3    | 1      |
| USGS-11532500 | 2023-01-12 | teste | 0.47  | −0.25 | 1.20 | NaN    |        |

- `media`, `q025`, `q975`: previsão e intervalo de 95% na escala de `y` (use `stats` para voltar a ft³/s).
- `escore`: quanto maior, mais anômalo. Modelos 1 e 2: 1/E[τ] (nos dias de validação e teste, a mesma fórmula aplicada à previsão do modelo). Modelo 3: −ELBO da janela, repetido em cada dia dela. É NaN nos dias sem valor visível.
- `alerta`: 1 se o escore passa de um limiar definido na `calibracao` (ex.: percentil 99, ou via conformal), nunca no teste. É a anomalia apontada pelo modelo: `add_alerts(out, limiar)`, com o limiar de `threshold_from_calibration`.

### Três avaliações separadas

| Avaliação    | Pergunta                                          | Colunas                                        | Métricas                                                           |
| ------------ | ------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------ |
| Reconstrução | o modelo acerta o valor quando o dado falta?      | `escondido_aval` (só dias normais) e `y_bruto` | RMSE, NLPD, cobertura do intervalo de 95%                          |
| Detecção     | o modelo aponta os dias com problema?             | `escore`/`alerta` contra `anomalia`            | AUC, recall e precisão, só no `teste`                              |
| Forecast     | o modelo prevê os próximos dias só com o passado? | alvos de `forecast_targets` (`avaliar = 1`)    | RMSE, MAE, cobertura e interval score por horizonte, só no `teste` |

Os dias escondidos são sorteados só entre dias sem código de problema, então a máscara não interfere na detecção.

Parte dos dias mais recentes, no bloco de teste, ainda é provisória na USGS e pode ter erros sem rótulo. Por isso as métricas finais devem separar dados `Approved` e `Provisional`.

### Forecast: origens e horizontes

- Origem: o dia em que a previsão é feita. O modelo só lê os dias visíveis (`visivel = 1`) até a origem, inclusive.
- Horizonte `h`: quantos dias depois da origem fica o dia previsto (`t = origem + h`).
- Origens: a cada `origin_step` dias dentro de cada bloco; a primeira é o último dia antes do bloco, e os alvos nunca saem do bloco. Com o padrão, são 30 origens na validação, 20 na calibração e 30 no teste, por estação.
- Papel dos blocos: `validacao` escolhe hiperparâmetros pelo erro de forecast; `calibracao` dá o fator conformal por horizonte (`forecast_conformal_factors`); `teste` mede uma vez.
- Alvos avaliados: dias com valor e sem anomalia (`avaliar = 1`), como na reconstrução.

`ForecastConfig(horizons=(1, 7, 30), origin_step=30)` é o padrão da comparação entre os modelos. Qualquer outro conjunto funciona como análise adicional, por exemplo `horizons=tuple(range(1, 31))` (curva de erro dia a dia), `horizons=(1, 7, 30, 90)` ou `origin_step=7` (mais origens). Tudo é determinístico: a mesma `serie` e a mesma configuração dão as mesmas origens e alvos para todos os modelos, sem arquivo a salvar. Horizontes longos têm menos alvos (a calibração tem 584 dias); confira `forecast_summary`.

Linhas de base: persistência (último valor visível até a origem) e climatologia (média do mesmo dia do ano no treino). Com os dados atuais, no teste, a persistência tem RMSE de 0,29 (h = 1), 0,57 (h = 7) e 0,94 (h = 30) na escala de `y`; a climatologia fica perto de 1,08 em todos os horizontes. Um modelo precisa superar as duas.

Saída do forecast: uma linha por (estação, origem, horizonte) com `sensor_id`, `origem`, `h`, `media`, `q025`, `q975` (e `logp`, opcional); confira com `check_forecast_output`. Há um exemplo na seção 7 do `03_guia_bases_modelos.ipynb`.

### Anomalias fora do treino

Os rótulos de problema são raros e se concentram em poucas estações. Com os dados atuais (200 estações de California, Montana e Minnesota), só 33 estações têm alguma anomalia no teste. Com poucas estações (por exemplo, `n_sensors=10`), é comum a `serie` ficar sem nenhuma anomalia em `validacao`, `calibracao` e `teste`, e as métricas de detecção ficam vazias.

Na `serie` comum, a saída foi usar mais estações e incluir estados frios, onde o rótulo `ICE` é mais frequente. Não escolhemos estações nem a `seed` pelas anomalias do teste, porque aí os resultados deixariam de representar uma estação qualquer.

Os rótulos também são inconsistentes: a mesma estação pode ter `ICE` em alguns invernos e só `ESTIMATED` em outros. A precisão deve ser lida como limite inferior.

Os detalhes estão em [`references/Consideracoes_anomalias.md`](references/Consideracoes_anomalias.md).

### Avaliar a detecção numa estação (caso local)

Para saber se o modelo detecta anomalias numa estação, ela precisa ter anomalias rotuladas no teste. Escolher a estação por isso não é vazamento, desde que a escolha seja feita antes de rodar o modelo:

| Situação                                                                                  | É vazamento?                                    |
| ----------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Escolher estações com anomalias no teste para avaliar a detecção, antes de rodar o modelo | não, mas o critério precisa estar no trabalho   |
| Usar o teste para ajustar o modelo, escolher hiperparâmetros ou o limiar                  | sim                                             |
| Rodar o modelo em várias estações e relatar só as que deram bom resultado                 | sim                                             |
| Apresentar o resultado dessas estações como se valesse para qualquer estação              | sim; o conjunto foi escolhido por ter anomalias |

O limiar de alerta (`threshold_from_calibration`) é o percentil dos escores da `calibracao` e não usa os rótulos, então basta a estação ter anomalias no teste. Para listar as candidatas, usando `por_bloco` e `cobertura` de [Cobertura fora do treino](#cobertura-fora-do-treino):

```python
anomalias = por_bloco["anomalias"].unstack()[ordem]
candidatas = pd.DataFrame({"anom_treino": anomalias["treino"], "anom_teste": anomalias["teste"],
                           "visivel_teste": cobertura["teste"]})
candidatas = candidatas[(candidatas["anom_teste"] >= 20) & (candidatas["visivel_teste"] >= 0.8)]
```

Com os dados atuais, 13 estações passam nesse critério (por exemplo, `USGS-11224000`, com 125 dias rotulados no teste).

Há três formas de avaliar a detecção numa estação:

1. Rótulos reais no teste: 2 ou 3 estações da lista de candidatas, escolhidas antes de rodar o modelo. Mede se o modelo detecta problemas reais em dados novos.
2. Dentro da amostra (treino): o GP Student-t marca como outliers, durante o ajuste, os pontos com E[τ] pequeno. Como os rótulos não entram no ajuste, comparar o escore do treino com a `anomalia` do treino não é vazamento. Mede se o modelo isola os pontos ruins dos dados que viu, mas não se generaliza.
3. Anomalias sintéticas: somar picos artificiais em dias do teste de uma estação limpa (por exemplo, +3 desvios na escala de `y`) e ver se o modelo os encontra. O gabarito é exato, mas os resultados só valem para esse tipo de pico.

## Condições e restrições dos dados

| Condição                                              | Padrão                                                                                    | Onde configurar                                                            |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Vazão média diária (`00060` / `00003`)                | fixo                                                                                      | `DownloadConfig` / `.env`                                                  |
| Período                                               | 2010-01-01 a 2025-12-31                                                                   | `DownloadConfig(date_start, date_end)`; `USGS_DATE_START`, `USGS_DATE_END` |
| Estados baixados                                      | California, Montana, Minnesota                                                            | `DownloadConfig(states, use_top_state)`                                    |
| Só locais do tipo Stream (`ST`)                       | fixo (exclui canais, valas, lagos, nascentes e riachos de maré)                           | `src/download.py`                                                          |
| Cobertura do registro no catálogo                     | toca o período (`overlaps`)                                                               | `DownloadConfig.require_full_coverage`                                     |
| Uma série por estação                                 | `primary` e, no empate, a mais antiga                                                     | `src/download.py` (`select_series`)                                        |
| Completude mínima no treino                           | ≥ 95% dos dias com valor                                                                  | `SelectionConfig.min_completeness`                                         |
| Fração de zeros no treino (exclui rios intermitentes) | ≤ 5%                                                                                      | `SelectionConfig.max_zero_frac`                                            |
| Vazão negativa                                        | estação descartada                                                                        | fixo                                                                       |
| Número de estações                                    | 10 no código (1 = univariado); a `serie` em uso (`serie_2010_2025_200est`) tem 200        | `SelectionConfig.n_sensors`                                                |
| Restringir a um conjunto de estações (ex.: vizinhas)  | desligado                                                                                 | `SelectionConfig.candidates`                                               |
| Proporção dos splits                                  | 60 / 15 / 10 / 15                                                                         | `SplitConfig.fracs`                                                        |
| Pontos escondidos por bloco fora do treino            | 10%                                                                                       | `SplitConfig.hidden_frac`                                                  |
| Tamanho das lacunas escondidas                        | 1 dia (isolado)                                                                           | `SplitConfig.hidden_block_len`                                             |
| Transformação                                         | `log1p` + padronização por estação                                                        | `SplitConfig.log_transform`                                                |
| Códigos que viram `anomalia = 1`                      | `EQUIP`, `ICE`, `BACKWATER`, `MAINT…`, `FLOOD` (e as abreviações Eqp, Ice, Bkw, Mnt, Fld) | `PROBLEM_QUALIFIERS` em `src/model_data.py`                                |

A API OGC devolve os qualificadores por extenso e em maiúsculas, juntados por `;` (ex.: `ESTIMATED;ICE`, `EQUIP;ESTIMATED`). `ESTIMATED`, `REVISED`, `FORCEINTERPOLATION`, `RATINGDEV` e outros registros de processamento não viram anomalia. A seção 4.1 do `02_serie_modelos.ipynb` lista os qualificadores reais e mostra quais viram anomalia.

## Vazamento de dados e viés

| Risco                                       | Por que acontece                                                                                                       | Como evitar                                                                                                                                                                                                                                     |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Split aleatório entre dias                  | dias vizinhos são quase iguais; o teste "vê" o treino                                                                  | splits em blocos cronológicos, com as mesmas datas de corte para todas as estações                                                                                                                                                              |
| Normalização com dados futuros              | média e desvio calculados com validação ou teste                                                                       | estatísticas só de `treino` com `visivel = 1`                                                                                                                                                                                                   |
| Seleção de estações olhando o futuro        | completude ou zeros calculados no período inteiro                                                                      | filtros calculados só no bloco `treino`                                                                                                                                                                                                         |
| Rótulos no treino                           | `anomalia`, `aprovacao` ou `qualificador` usados como entrada do modelo ou para montar a `serie`                       | nenhuma função de treino ou seleção usa essas colunas; a `serie` compartilhada não é filtrada por número de anomalias                                                                                                                           |
| Otimização tocando o teste                  | hiperparâmetros ou limiares escolhidos olhando o teste                                                                 | otimização Bayesiana só em `validacao`, conformal só em `calibracao`, teste usado uma vez                                                                                                                                                       |
| Ponto escondido usado na própria previsão   | o valor verdadeiro entra no ajuste                                                                                     | `visivel = 0` nos escondidos; os modelos só recebem `visivel = 1`                                                                                                                                                                               |
| Reconstrução fácil demais                   | dia isolado escondido tem vizinhos observados dos dois lados                                                           | reportar também `hidden_block_len > 1` (ex.: 7 dias) para simular lacunas reais                                                                                                                                                                 |
| Janelas atravessando splits (GPLVM)         | uma janela mistura dias de treino e teste                                                                              | `gplvm_inputs` monta as janelas dentro de cada split; na sequência do forecast (`gplvm_sequence`), essas janelas têm `split = 'misto'` e ficam fora do ajuste da dinâmica                                                                       |
| Futuro na entrada do forecast               | o modelo lê dias depois da origem (por exemplo, `rnn_in` inteiro no RGP-t, ou uma RNN bidirecional)                    | usar só as entradas cortadas na origem (`gp_forecast_inputs`, `rgp_forecast_inputs`, `gplvm_forecast_inputs`)                                                                                                                                   |
| Um único intervalo para todos os horizontes | o erro cresce com o horizonte; um fator conformal único deixa h = 30 com cobertura baixa                               | fator conformal por horizonte, calculado na `calibracao`                                                                                                                                                                                        |
| Dados provisórios no teste                  | os últimos anos costumam ser `Provisional`, com erros ainda não revisados nem rotulados                                | conferir `split_summary` e reportar o desempenho separando `Approved` e `Provisional`                                                                                                                                                           |
| Rótulos incompletos                         | há dias problemáticos sem código; cheias reais não têm código                                                          | tratar a precisão como limite inferior; inspecionar os maiores escores fora dos dias rotulados                                                                                                                                                  |
| Código `ESTIMATED`                          | o valor já foi corrigido pela USGS, a anomalia pode ter sido apagada                                                   | não entra em `anomalia`; analisar à parte se necessário                                                                                                                                                                                         |
| `ICE` sazonal                               | gelo se repete todo inverno e pode ser aprendido como normal                                                           | analisar o recall por código; estações frias concentram esse rótulo                                                                                                                                                                             |
| Escolha de estações pelas anomalias         | montar a `serie` (ou escolher a `seed`) para ter anomalias no teste; ou relatar só as estações em que o modelo foi bem | para a `serie`, aumentar `n_sensors` ou incluir estados sem olhar os rótulos; para o caso local, escolher a estação pelos rótulos antes de rodar o modelo (veja [Avaliar a detecção numa estação](#avaliar-a-detecção-numa-estação-caso-local)) |
| `serie` montada de novo para cada modelo    | os dias escondidos dependem do conjunto de estações; outra seleção muda a máscara                                      | salvar a `serie` uma vez e todos lerem o mesmo arquivo (veja [Uma `serie` para todos os modelos](#uma-serie-para-todos-os-modelos))                                                                                                             |
| Cobertura só checada no treino              | uma estação completa no treino pode estar quase vazia no teste                                                         | conferir a cobertura por bloco (veja [Cobertura fora do treino](#cobertura-fora-do-treino))                                                                                                                                                     |
| Conformal em série temporal                 | o split conformal supõe dados trocáveis, o que não vale no tempo                                                       | calibração logo antes do teste; o conformal adaptativo (ACI) é uma alternativa                                                                                                                                                                  |
| Mudança ao longo dos anos                   | regulação, clima ou troca de equipamento alteram a série                                                               | comparar as métricas entre validação e teste                                                                                                                                                                                                    |

## Dados baixados

Configuração padrão:

- parâmetro: `00060` (discharge)
- estatística: `00003` (média diária)
- janela temporal: `2010-01-01` a `2025-12-31`
- estados: California (1.002 séries), Montana (263) e Minnesota (139), 1.404 séries ao todo; 4 delas não têm dados no período
- unidade de vazão nos dados crus: ft³/s, com conversão local para m³/s em alguns fluxos analíticos (`df_full`)

Em `data/usgs/` também há um catálogo de séries contínuas e pares de estações próximas (NLDI), usados só na exploração inicial. Nem toda série contínua tem intervalo de 15 minutos; confira a frequência de cada estação antes de usar.

## Dependências

Em `requirements.txt`:

- requests
- pandas
- pyarrow
- numpy
- matplotlib
- scipy
- statsmodels
- python-dotenv
- ipykernel
- torch, gpytorch e botorch (modelos)

O `torch` do `pip` padrão é a versão para CPU. Para usar GPU, instale antes a versão indicada em https://pytorch.org/get-started/locally/ e depois rode `pip install -r requirements.txt`.

## Testes

O repositório não tem testes automatizados. As conferências da base estão na seção 4 do `02_serie_modelos.ipynb`, e `src/evaluation.py` e `src/forecast.py` checam o formato das saídas dos modelos antes de calcular as métricas.

## Autoria

| Parte                                                                                            | Autoria          |
| ------------------------------------------------------------------------------------------------ | ---------------- |
| Modelo 1, GP Student-t (`src/model1_gp.py`)                                                      | Alisson Ursulino |
| Modelo 2, RGP-t (`src/model2_rgp.py`)                                                            | Murilo           |
| Modelo 3, Bayesian GPLVM (`src/gplvm3/`) e exploração da API (`notebooks/usgs_streamflow.ipynb`) | Kaylany          |

## Referências da USGS

- [API OGC Water Data](https://api.waterdata.usgs.gov/ogcapi/v1?f=html)
- [Coleções disponíveis](https://api.waterdata.usgs.gov/ogcapi/v1/collections?f=json)
- [Schema de monitoring-locations](https://api.waterdata.usgs.gov/ogcapi/v1/collections/monitoring-locations/schema?f=json)
- [Schema de time-series-metadata](https://api.waterdata.usgs.gov/ogcapi/v1/collections/time-series-metadata/schema?f=json)
- [Schema de daily](https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/schema?f=json)
- [Schema de continuous](https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/schema?f=json)
