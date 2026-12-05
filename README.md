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

Recomenda-se utilizar uma versão comum do Python na equipe (ex.: **Python 3.11**) e ambiente virtual isolado:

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
- Python: `3.13.6`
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

O intervalo de teste contém **184 dias**. Desses, **177** têm consumo observado válido; **128** têm também histórico válido suficiente para produzir as defasagens e a média móvel. As métricas abaixo comparam os mesmos 128 dias, para todos os métodos:

| Método | Amostras | MAE (kWh) | RMSE (kWh) |
| :--- | ---: | ---: | ---: |
| Linear | 128 | 4,078762 | 5,391032 |
| Ridge (`alpha=10`) | 128 | **4,064366** | **5,310578** |
| Persistência (dia anterior) | 128 | 5,455189 | 7,263030 |

Ridge teve o menor MAE e RMSE no teste, com uma melhora pequena sobre a regressão linear e maior sobre a persistência. Isso descreve apenas este período de teste e não garante o mesmo desempenho em outros períodos ou residências. Os resíduos médios (observado − previsto) foram **0,012736 kWh** para Linear, **−0,110276 kWh** para Ridge e **0,269726 kWh** para persistência. O desvio-padrão dos resíduos de Ridge foi **5,330295 kWh**; seu maior erro absoluto foi **22,211550 kWh**.

O diagnóstico não encontrou valores de `lag_1`, `lag_2`, `lag_7` ou `media_7d` fora das faixas observadas no treino para os dias avaliados. Isso não elimina os limites de extrapolação: os dados são de uma única residência e de 2007–2009, e os modelos não incorporam variáveis externas como clima, ocupação ou mudanças nos equipamentos. A previsão é de **um dia à frente**, não uma projeção recursiva confiável para muitos dias. Dias sem sete consumos anteriores válidos não são avaliados, pois não há histórico suficiente.

`python -m src.prediction` reproduz a avaliação e gera `results/metricas_teste.csv`, `results/previsoes_teste.csv`, `results/grafico_previsoes_teste.png` e `results/grafico_residuos_teste.png`. Os gráficos usam pelo menos 30 dias do teste; o gráfico de previsões padrão usa 45 dias. Os resultados devem ser regenerados após qualquer alteração nos dados, atributos ou modelos.

### Responsabilidade da Pessoa 3 — previsão e avaliação

O módulo `src/prediction.py` carrega os modelos ajustados, produz previsões Linear, Ridge e persistência, calcula MAE/RMSE e resíduos, salva os resultados e disponibiliza as funções usadas pela interface. Os testes em `tests/test_prediction.py` cobrem, entre outros casos, histórico insuficiente, uso de atributos passados, comparação das métricas, gráficos e geração dos artefatos experimentais. `tests/test_app.py` verifica a leitura do CSV de métricas pela interface.

As verificações automatizadas podem ser executadas com `python -m pytest`. A conferência manual da agregação da base está documentada em `DADOS.md`. A paridade visual entre a interface e os arquivos exportados deve ser conferida durante a demonstração da aplicação.

---

## Evidências Manuais Obrigatórias

| Caso | Entrada | Saída Esperada | Saída Obtida | Comando / Evidência |
| :--- | :--- | :--- | :--- | :--- |
| Agregação diária real | Dia `15/03/2008` (1.440 minutos em `household_power_consumption.txt` vs `data/dados_diarios.csv`) | Soma ÷ 60 igual ao valor em `data/dados_diarios.csv` com tolerância absoluta `< 10⁻⁶ kWh` | Direto do `.txt`: `26,271666666666682 kWh`; no CSV (`2008-03-15`): `26.271666666666665 kWh` (`medicoes_validas=1440`, `valido=True`); diferença `~10⁻¹⁴ kWh` | Conferência manual documentada em `DADOS.md` e verificada em `data/dados_diarios.csv` |
| Caso principal | *(Pendente integração P3)* | | | |
| Caso-limite (histórico insuficiente / sem observado) | *(Pendente integração P3)* | | | |
| Entrada inválida | `data_inicio = 2009-07-10`, `data_fim = 2009-07-01` (inicial > final) e `data_inicio = 2009-06-30`, `data_fim = 2009-07-05` (fora do teste) | Mensagem clara de erro e nenhuma execução registrada em `results/historico.csv` | `validar_intervalo_teste` retornou `"A data inicial não pode ser posterior à data final. Nenhuma execução foi registrada."` e `"O intervalo deve estar contido no período de teste (01/07/2009 a 31/12/2009). Nenhuma execução foi registrada."` *(restante da validação na interface via `prever_periodo` pendente de P3)* | `app.py` (`validar_intervalo_teste` / `renderizar_aba_previsao`) |
| Paridade (`prever_periodo` vs interface vs `previsoes_teste.csv`) | *(Pendente integração P3)* | | | |
| Persistência e exportação | *(Pendente integração P3 na interface)* | | | |
| Reprodução em clone limpo | *(Pendente conclusão final)* | | | |
