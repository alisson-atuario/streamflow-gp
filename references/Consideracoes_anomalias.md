# Anomalias rotuladas fora do treino

Notas sobre a falta de dias rotulados na validação, na calibração e no teste, e sobre como escolhemos os estados e o número de estações. As contagens das seções 1 e 2 foram feitas quando a base tinha só a Califórnia; as da seção 4 são da base atual, com 200 estações de três estados.

## 1. O problema

Com 10 estações da Califórnia, o bloco de teste saía sem nenhuma anomalia. Anomalias recentes existem: na rede toda são 1.606 dias rotulados no período de teste. Elas estão concentradas em poucas estações. Das 396 estações da Califórnia que passam nos filtros (completude ≥ 95% e zeros ≤ 5% no treino), 23 têm algum dia rotulado no teste, com 590 dias no total. Um sorteio de 10 entre 396 quase sempre deixa essas 23 de fora.

Afrouxar os filtros ajuda pouco. Com `min_completeness=0.80` e `max_zero_frac=0.20`, passam 536 estações e 30 delas têm anomalia no teste (860 dias). O que falta são rótulos.

## 2. O que testamos

### Mais estações (`n_sensors`)

| `n_sensors` | anomalias no teste | estações com anomalia no teste |
|---|---|---|
| 10 | 0 | 0 |
| 20 | 18 | 1 |
| 50 | 30 | 2 |
| 396 (todas as elegíveis) | 590 | 23 |

Com as 396 também aparecem anomalias na validação (311) e na calibração (285), e as métricas de detecção deixam de ficar vazias. A `serie` passa a ter 2,3 milhões de linhas, o que não pesa no GP Student-t, que roda uma estação por vez, mas pesa no RGP-t e no GPLVM, que recebem todas juntas.

### Escolher estações com `candidates`

Escolher estações porque elas têm anomalia no teste é vazamento: a avaliação passa a depender dos rótulos do teste. Escolher pelas anomalias do treino também usa rótulo na seleção e rendeu pouco. Entre as 44 estações com anomalia no treino, o sorteio de 10 deu 33 dias rotulados no teste, todos na mesma estação.

O `candidates` fica para critérios externos, como as estações vizinhas de `pares_nldi_*_150km.csv`.

### Bloco de teste maior

Mudar as frações muda o período de treino e, com ele, as estações que passam nos filtros. O sorteio vira outro, e o resultado é instável: 12 dias rotulados no teste com `fracs=(0.50, 0.15, 0.10, 0.25)` e nenhum com `(0.40, 0.15, 0.15, 0.30)`.

### Trocar a `seed`

Algumas sementes dão de 4 a 18 dias no teste. Escolher a semente olhando para o teste é o mesmo vazamento de escolher as estações.

## 3. O que adotamos

- Mais estações na base: `n_sensors=200`.
- Estados frios junto com a Califórnia, onde o rótulo `ICE` é raro. A base atual tem California, Montana e Minnesota.
- Se 200 estações pesarem no RGP-t ou no GPLVM, o treino pode usar um subconjunto, e a detecção é medida em todas as estações em que o modelo puder ser aplicado.

### Onde mudar os estados

No `01_download.ipynb`, em `DownloadConfig`:

```python
cfg = DownloadConfig(
    date_start="2010-01-01",
    date_end="2025-12-31",
    states=("California", "Minnesota", "Montana"),   # nomes por extenso, como em state_name
    use_top_state=False,         # com True, só fica o estado com mais estações
    require_full_coverage=False,
    all_columns=True,
    max_sites=None,
    seed=42,
    batch_size=8,
)
selected, summary = run_pipeline(cfg)
```

- `use_top_state` precisa ser `False`. Com `True`, a seleção é reduzida ao estado com mais estações, mesmo com `states` preenchido (`select_series`, em `src/download.py`). Foi isso que limitou o primeiro download à Califórnia.
- Com `states=None` e `use_top_state=True`, o código consulta os locais Stream dos 3 estados com mais estações (Califórnia, Texas e Flórida) e fica com o primeiro, a Califórnia, com 1.002 estações.
- As séries que já estão em disco são reaproveitadas. O `daily_..._selected.csv` é substituído pela lista nova.
- Um estado grande tem perto de 1.000 estações, cerca de 125 lotes.

A rede inteira (`states=None`, `use_top_state=False`) tem 66 estados e territórios e cerca de 11.300 estações com série no período, antes do filtro de locais Stream. São 66 consultas de locais e mais de mil lotes, ou seja, horas de download.

### Onde mudar os filtros

No `02_serie_modelos.ipynb`, em `SelectionConfig` (com outro `NOME`):

```python
SELECAO = SelectionConfig(
    n_sensors=200,           # quantas estações entram na serie
    min_completeness=0.95,   # fração mínima de dias com valor no treino
    max_zero_frac=0.05,      # fração máxima de vazão zero no treino (exclui rios intermitentes)
    candidates=None,         # ou uma tupla de IDs para restringir a escolha
    seed=42,
)
```

Os filtros são calculados só no bloco de treino. Se `n_sensors` passar do número de estações elegíveis, aparece o erro `Só N estações passam nos filtros; pedido: M`.

Depois de mudar os estados, rodar o `01_download.ipynb` até `summary["pending"]` zerar e então o `02_serie_modelos.ipynb`, com o kernel reiniciado.

## 4. Anomalias na base atual

São 862 dias rotulados no teste, em 33 das 200 estações. As que têm mais:

| Estação | Dias de anomalia no teste |
|---|---|
| USGS-11224000 | 125 |
| USGS-05330000 | 90 |
| USGS-10336660 | 88 |
| USGS-11370500 | 72 |

Uma estação com muitos rótulos no treino pode não ter nenhum depois. A `USGS-04010500` tem 374 dias rotulados no treino e zero na validação, na calibração e no teste. Da validação em diante (agosto de 2019), os qualificadores dela são vazio (1.358 dias) ou `ESTIMATED` (980 dias), que não conta como anomalia.

Para ver num gráfico uma estação com anomalias no teste:

```python
sid = (serie[(serie["split"] == "teste") & (serie["anomalia"] == 1)]
       .groupby("sensor_id").size().idxmax())
```

Isso serve para visualizar. Montar a `serie` com esse critério seria vazamento.

## 5. Rótulos inconsistentes

A USGS nem sempre marca o mesmo problema do mesmo jeito. Em 50 das 200 estações há invernos (novembro a abril) com pelo menos 10 dias `ICE` e outros com pelo menos 10 dias só `ESTIMATED`, sem nenhum `ICE`. Na `USGS-12355500`, por exemplo, os invernos de 2016, 2018, 2023 e 2024 têm `ICE`, e os outros têm só `ESTIMATED`. Um alerta do modelo num desses invernos conta como falso positivo mesmo que haja gelo, e por isso lemos a precisão como limite inferior.
