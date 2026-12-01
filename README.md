# Previsão de Consumo Diário de Energia Elétrica Residencial

Projeto acadêmico de Inteligência Artificial para previsão de consumo diário de energia elétrica (em kWh), com horizonte de 1 dia, comparando Regressão Linear, Regressão Ridge e Baseline de Persistência sobre o dataset *Individual Household Electric Power Consumption* (UCI).

## Divisão de Responsabilidades

- **P1 — Dados e qualidade**: `src/config.py`, `src/data_prep.py`, `data/dados_diarios.csv`, `DADOS.md`, `tests/test_data_prep.py`
- **P2 — Atributos e treinamento**: `src/train.py`, `models/linear.joblib`, `models/ridge.joblib`, `tests/test_train.py`
- **P3 — Inferência e avaliação**: `src/prediction.py`, `results/metricas.csv`, `results/previsoes_teste.csv`, `results/comparacao.png`, `results/residuos.png`, `tests/test_prediction.py`
- **P4 — Interface e demonstração**: `app.py`
- **P5 — Persistência e integração**: `src/storage.py`, `tests/test_storage.py`, `requirements.txt`, `README.md`, `USO_DE_FERRAMENTAS.md`, gestão do repositório Git

## Fluxo de Trabalho (Git)

- Cada integrante trabalha em **branches curtas** a partir da `main` e integra diariamente na `main`.
- Cada integrante escreve os testes automatizados do próprio módulo em `tests/` (arquivos separados por responsável).
- A unidade de energia adotada em todo o sistema é **kWh**.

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

*(Preencher após validação final com as versões exatas de Python e bibliotecas testadas pela equipe.)*

- Python: `TBD`
- pandas: `TBD`
- numpy: `TBD`
- scikit-learn: `TBD`
- joblib: `TBD`
- streamlit: `TBD`
- matplotlib: `TBD`
- pytest: `TBD`

---

## Seleção de Hiperparâmetro (Ridge) e Cobertura no Teste

*(Preencher antes da avaliação final no conjunto de teste — P2 / P3.)*

- Grade testada ($\alpha$): `[0.01, 0.1, 1, 10, 100]`
- RMSE de validação por candidato: `TBD`
- $\alpha$ escolhido: `TBD`
- Cobertura no conjunto de teste (184 dias): `TBD` dias previsíveis / `TBD` dias avaliáveis

---

## Evidências Manuais Obrigatórias

| Caso | Entrada | Saída Esperada | Saída Obtida | Comando / Evidência |
| :--- | :--- | :--- | :--- | :--- |
| Agregação diária real | | | | |
| Caso principal | | | | |
| Caso-limite (histórico insuficiente / sem observado) | | | | |
| Entrada inválida | | | | |
| Paridade (`prever_periodo` vs interface vs `previsoes_teste.csv`) | | | | |
| Persistência e exportação | | | | |
| Reprodução em clone limpo | | | | |
