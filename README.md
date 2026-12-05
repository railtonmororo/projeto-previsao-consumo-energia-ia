# Previsão de Consumo Diário de Energia Elétrica Residencial

Projeto acadêmico de Inteligência Artificial (**Questão 6 — Sistema de previsão de consumo de energia**) para previsão de consumo diário de energia elétrica (em **kWh**), com horizonte de 1 dia.

- **Problema:** prever o consumo diário total de energia elétrica (em kWh) do dia seguinte a partir de histórico diário agregado e atributos de calendário, respeitando a ordem temporal sem vazamento de dados futuros.
- **Público-alvo:** residentes/gestores domésticos interessados em acompanhar e estimar o consumo diário de energia elétrica, bem como estudantes e pesquisadores que avaliam modelos de regressão em séries temporais de consumo residencial.
- **Técnicas:** Regressão Linear, Regressão Ridge (regularização L2) e Baseline de Persistência (consumo do dia anterior).
- **Fonte dos dados:** *Individual Household Electric Power Consumption* (UCI Machine Learning Repository) — https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption (detalhes de acesso, recorte, licença, SHA-256 e contagens documentados em `DADOS.md`).

## Integrantes

| Nome | Matrícula |
| :--- | :--- |
| Caina Farias da Silva | 571482 |
| Gisele Gomes Costa | 554670 |
| Jose Humberto Clemente Freitas Filho | 566061 |
| Jose Luis Henrique Carreiro dos Reis | 541970 |
| Railton Araujo Mororo | 570404 |

---

## Ambiente e Instalação

Recomenda-se utilizar uma versão comum do Python na equipe (ex.: **Python 3.14.10**) e ambiente virtual isolado:

```bash
python -m venv .venv
```

Ativar o ambiente virtual:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux/macOS:** `source .venv/bin/activate`

Instalar dependências:

```bash
python -m pip install -r requirements.txt
```

---

## Execução

Todos os comandos devem ser executados a partir da raiz do repositório com o ambiente virtual ativo.

### Reprodução integral
Requer o arquivo oficial `individual+household+electric+power+consumption.zip` em `data/raw/` (com SHA-256 conferido em `DADOS.md`):

```bash
python -m src.data_prep
python -m src.train
python -m src.prediction
python -m pytest
streamlit run app.py
```

### Demonstração rápida
Com os artefatos oficiais (`data/dados_diarios.csv`, `models/` e `results/`) já disponíveis no repositório:

```bash
python -m pytest
streamlit run app.py
```

---

## Ambiente Computacional e Versões Testadas

Versões usadas no ambiente `.venv` do Windows. A reprodução experimental foi executada com esses artefatos.

- Sistema operacional: Windows (x86_64)
- Python: `3.14.10`
- pandas: `3.1.2`
- numpy: `2.5.5`
- scikit-learn: `1.9.1`
- joblib: `1.6.0`
- streamlit: `1.68.0`
- matplotlib: `3.11.2`
- pytest: `9.2.0`

---

## Treinamento e avaliação experimental

A divisão é cronológica: treino em `2007-01-01`–`2008-12-31`, validação em `2009-01-01`–`2009-06-30` e teste reservado em `2009-07-01`–`2009-12-31`. Os atributos são construídos no calendário completo antes dos recortes, usando apenas consumos anteriores ao dia previsto. No teste, os valores observados dos dias passados podem alimentar as defasagens, mas os modelos permanecem ajustados somente com o treino.

Ridge foi selecionado pela menor RMSE na validação, com grade de `alpha` `[0.01, 0.1, 1, 10, 100]` (`Ridge(solver="cholesky")`). O melhor valor foi **`alpha=10`** (`models/ridge.joblib`, ajustado exclusivamente no treino; tempo de execução em CPU: `0,118 s`). A normalização das variáveis de consumo e a codificação one-hot de dia da semana e mês são ajustadas dentro do pipeline com os dados de treino.

- Amostras avaliáveis no ajuste/seleção (P2): **465** no treino (`2007-01-01` a `2008-12-31`) e **104** na validação (`2009-01-01` a `2009-06-30`).
- RMSE de validação por candidato (em kWh): `LinearRegression = 5.440946` | `alpha=0.01: 5.440866` | `alpha=0.1: 5.440161` | `alpha=1: 5.434460` | **`alpha=10: 5.429729`** | `alpha=100: 5.618446`.
- Nota sobre colinearidade (`LinearRegression`): a codificação one-hot completa de `dia_semana` e `mes` com intercepto gera colinearidade perfeita entre as indicadoras e o intercepto; o `scikit-learn` resolve por mínimos quadrados de norma mínima (SVD/`lstsq`), mantendo previsões bem definidas enquanto o `Ridge` regulariza explicitamente os coeficientes.

O intervalo de teste (`2009-07-01` a `2009-12-31`) contém **184 dias de calendário**. Desses:
- **177 dias (96,20%)** possuem consumo observado válido (`valido = True`).
- **135 dias (73,37%)** são **previsíveis** (possuem sete dias anteriores contínuos com medição válida).
- **128 dias (69,57%)** são **avaliáveis** (são previsíveis e possuem consumo observado válido).
- **7 dias (3,80%)** são previsíveis sem consumo observado válido (`kwh = NaN`), recebendo previsão sem entrar em métricas ou resíduos.
- **49 dias (26,63%)** são recusados por histórico insuficiente.

As métricas abaixo comparam os **mesmos 128 dias avaliáveis** para os três métodos:

| Método | Amostras (`n_dias`) | MAE (kWh) | RMSE (kWh) |
| :--- | ---: | ---: | ---: |
| Linear | 128 | 4,078762 | 5,391032 |
| Ridge (`alpha=10`) | 128 | **4,064366** | **5,310578** |
| Persistência (dia anterior) | 128 | 5,455189 | 7,263030 |

Ridge obteve o menor MAE e RMSE no teste, com diferença pequena sobre a regressão linear e ganho mais expressivo sobre a persistência. Esse resultado descreve exclusivamente o período de teste avaliado e não garante o mesmo desempenho em outros períodos ou residências. Os resíduos médios (observado − previsto) foram **0,012736 kWh** para Linear, **−0,110276 kWh** para Ridge e **0,269726 kWh** para Persistência. O desvio-padrão dos resíduos de Ridge foi **5,330295 kWh**.

**Exemplos de erro relevante no teste (Ridge):**
- **`2009-12-24`** (maior erro absoluto: **22,211550 kWh**): observado `48,431567 kWh` vs. Ridge `26,220017 kWh` (Linear `27,027248 kWh`; Persistência `24,253333 kWh`). O pico elevado não foi antecipado pelos sete dias anteriores nem por variáveis externas ausentes do modelo (como rotina de véspera de feriado ou clima).
- **`2009-12-20`** (segundo maior erro absoluto: **16,681818 kWh**): observado `19,069433 kWh` vs. Ridge `35,751251 kWh` (Linear `37,095685 kWh`; Persistência `36,738900 kWh`). Após dias anteriores de consumo alto, houve queda brusca não capturada apenas pelas defasagens recentes e pelo calendário.

O diagnóstico não encontrou valores de `lag_1`, `lag_2`, `lag_7` ou `media_7d` fora das faixas observadas no treino para os dias avaliados. Isso não elimina os limites de extrapolação: os dados são de uma única residência e de 2007–2009, e os modelos não incorporam variáveis externas como clima, ocupação ou mudanças nos equipamentos. A previsão é de **um dia à frente**, não uma projeção recursiva confiável para muitos dias. Dias sem sete consumos anteriores válidos não são avaliados, pois não há histórico suficiente.

`python -m src.prediction` reproduz a avaliação e gera `results/metricas.csv`, `results/previsoes_teste.csv` (184 linhas com dias previsíveis, sem observado e recusas), `results/comparacao.png` e `results/residuos.png`. Os gráficos preservam lacunas (`NaN`) sem interligá-las; `comparacao.png` exibe janela de 45 dias corridos (acima do mínimo de 30 dias). Os resultados devem ser regenerados após qualquer alteração nos dados, atributos ou modelos.

### Inferência, avaliação e verificação automatizada

O módulo `src/prediction.py` carrega os modelos ajustados, valida datas no intervalo oficial de teste (`2009-07-01` a `2009-12-31`), produz previsões `linear`, `ridge` e `ingenuo` (persistência), calcula MAE/RMSE e resíduos, gera os artefatos experimentais e atende às consultas da interface `app.py`. A suíte `python -m pytest` executa **60 testes automatizados** cobrindo preparação de dados (`tests/test_data_prep.py`), atributos/treinamento sem vazamento (`tests/test_train.py`), inferência/avaliação (`tests/test_prediction.py`), persistência (`tests/test_storage.py`) e leitura de métricas na interface (`tests/test_app.py`).

---

## Evidências Manuais Obrigatórias

| Caso | Entrada | Saída Esperada | Saída Obtida | Comando / Evidência |
| :--- | :--- | :--- | :--- | :--- |
| Agregação diária real | Dia `15/03/2008` (1.440 minutos em `household_power_consumption.txt` vs. `data/dados_diarios.csv`) | Soma ÷ 60 igual ao valor em `data/dados_diarios.csv` com tolerância absoluta `< 10⁻⁶ kWh` | Direto do `.txt`: `26,271666666666682 kWh`; no CSV (`2008-03-15`): `26.271666666666665 kWh` (`medicoes_validas=1440`, `valido=True`); diferença `~10⁻¹⁴ kWh` | Conferência manual documentada em `DADOS.md` e verificada em `data/dados_diarios.csv` |
| Caso principal | Intervalo `2009-07-01` a `2009-07-09` (9 dias válidos na aba `Previsão`) | Janela dos 7 dias anteriores, três previsões + observado em kWh, gráfico comparativo e exportação CSV | 9 dias previstos sem erros (`erro=""`); ex. `2009-07-01`: `observado=20.305700`, `prev_linear=20.020265`, `prev_ridge=21.029364`, `prev_ingenuo=19.874100` kWh | `src.prediction.prever_periodo("2009-07-01", "2009-07-09")` e `app.py` (aba `Previsão`) |
| Caso-limite (histórico insuficiente e alvo sem observado) | Intervalo real `2009-07-10` a `2009-07-12` | `2009-07-10` (sem observado) previsto; `2009-07-11` e `2009-07-12` recusados com explicação, preservando `observado` válido | `2009-07-10`: `observado=NaN`, `prev_linear=16.474533`, `prev_ridge=17.114789`, `prev_ingenuo=14.104200`, `erro=""`; `2009-07-11` (`obs=16.566133`) e `2009-07-12` (`obs=8.557967`) com previsões `NaN` e `erro="Histórico insuficiente para prever ..."` | `src.prediction.prever_periodo("2009-07-10", "2009-07-12")` e `tests/test_prediction.py` |
| Entrada inválida | `2009-07-10` a `2009-07-01` (inicial > final) e `2009-06-30` a `2009-07-05` (fora do teste) | Mensagem clara de erro / `ValueError` e nenhuma execução registrada em `results/historico.csv` | `app.validar_intervalo_teste` e `prever_periodo` rejeitaram ambas (`"A data inicial não pode ser posterior à data final."` e período fora de `2009-07-01` a `2009-12-31`); nenhum registro gravado | `app.py` (`validar_intervalo_teste`), `src/prediction.py` (`prever_periodo`) e `tests/test_prediction.py` |
| Paridade (`prever_periodo` vs. interface vs. `previsoes_teste.csv`) | Intervalo `2009-07-01` a `2009-07-15` (15 dias, incluindo 1 sem observado e 5 recusas) | Datas, lacunas (`NaN`) e previsões idênticas entre `prever_periodo`, CSV exportado e `results/previsoes_teste.csv` (tolerância `< 10⁻⁶ kWh`) | Datas e posições de `NaN` 100% idênticas; diferença absoluta máxima `0.0` (`observado`, `prev_linear`, `prev_ingenuo`) e `3.55e-15 kWh` (`prev_ridge`) | Comparação direta `prever_periodo`, `to_csv(index=False)` e `results/previsoes_teste.csv` |
| Persistência e exportação | Duas consultas (`2009-07-01`–`2009-07-03` e `2009-07-10`–`2009-07-11`, `alpha=10.0`), reabertura e exportação CSV | Histórico preserva ambas as execuções (5 linhas) ao reiniciar; download CSV não duplica registros | Dois `id_execucao` UTC ISO 8601 distintos gravados (`5` linhas); `listar_execucoes` manteve `5` linhas após reabertura e após `to_csv(index=False)`; interface usa `st.session_state` | `src.storage` (`salvar_execucao`, `listar_execucoes`), `tests/test_storage.py` e `app.py` |
| Reprodução | Ambiente `.venv` com `requirements.txt`, dados em `data/raw/` e execução integral dos scripts e testes | Reprodução dos artefatos oficiais, métricas e aprovação de toda a suíte `pytest` | `python -m src.data_prep`, `python -m src.train`, `python -m src.prediction` reproduziram os números oficiais; `python -m pytest -v` aprovou `60 passed` (0 warnings). *(Validar também em clone limpo em outro computador antes da apresentação.)* | `python -m pip install -r requirements.txt`, scripts `src.*` e `python -m pytest -v` |
