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

*(Versões validadas em `.venv` no Windows com a suíte `pytest`; confirmar após a integração final com P3 e P4.)*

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

## Seleção de Hiperparâmetro (Ridge) e Cobertura no Teste

*(Preenchido para a P2; cobertura no teste reservada à P3.)*

- Amostras avaliáveis (P2): **465** no treino (`2007-01-01` a `2008-12-31`) e **104** na validação (`2009-01-01` a `2009-06-30`)
- Grade testada ($\alpha$, `Ridge(solver="cholesky")`): `[0.01, 0.1, 1, 10, 100]`
- RMSE de validação por candidato: `LinearRegression = 5.440946` | `alpha=0.01: 5.440866` | `alpha=0.1: 5.440161` | `alpha=1: 5.434460` | **`alpha=10: 5.429729`** | `alpha=100: 5.618446` (em kWh)
- $\alpha$ escolhido: **`10`** (`models/ridge.joblib`, ajustado exclusivamente no treino; tempo de execução em CPU: `0,118 s`)
- Nota sobre colinearidade (`LinearRegression`): a codificação one-hot completa de `dia_semana` e `mes` com intercepto gera colinearidade perfeita entre as indicadoras e o intercepto; o `scikit-learn` resolve por mínimos quadrados de norma mínima (SVD/`lstsq`), mantendo previsões bem definidas enquanto o `Ridge` regulariza explicitamente os coeficientes.
- Cobertura no conjunto de teste (184 dias): `TBD` dias previsíveis / `TBD` dias avaliáveis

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
