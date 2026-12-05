# Uso de Ferramentas e Assistentes

Registro transparente das bibliotecas, ferramentas de desenvolvimento e assistentes de IA utilizados no projeto, em conformidade com as diretrizes da disciplina. A equipe responde integralmente pelo código, pela execução experimental e pelas conclusões apresentadas.

## Bibliotecas e Ferramentas Utilizadas

| Ferramenta / Biblioteca | Versão Testada | Finalidade no Projeto |
| :--- | :--- | :--- |
| Python | `3.14.10` | Linguagem de execução de todo o pipeline, testes e interface |
| `pandas` | `3.1.2` | Leitura, limpeza, reindexação temporal e manipulação dos CSVs |
| `numpy` | `2.5.5` | Operações numéricas e validação de finitude/NaNs |
| `scikit-learn` | `1.9.1` | Pré-processamento (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`), `Pipeline`, `LinearRegression`, `Ridge` e métricas (`mean_absolute_error`, `root_mean_squared_error`) |
| `joblib` | `1.6.0` | Serialização e carregamento dos modelos treinados (`models/*.joblib`) |
| `streamlit` | `1.68.0` | Interface web interativa (`app.py`) com abas, formulários, estado de sessão e exportação CSV |
| `matplotlib` | `3.11.2` | Gráficos da série histórica na interface e gráficos experimentais em `results/` |
| `pytest` | `9.2.0` | Suíte de testes unitários automatizados em `tests/` |
| Git / GitHub | — | Controle de versão, integração por branches e marcação da entrega |

## Registro por Etapa e Integrante

| Integrante | Etapa / Arquivo | Ferramenta / Assistente | Finalidade | Validação / Conferência Realizada |
| :--- | :--- | :--- | :--- | :--- |
| P1 (José Luís) | Dados e qualidade (`src/config.py`, `src/data_prep.py`, `data/dados_diarios.csv`, `DADOS.md`, `tests/test_data_prep.py`) | Python, `pandas`, `numpy`, `pytest` e apoio de IDE/assistente de código | Preparação dos dados diários (2007–2009), documentação das contagens, SHA-256 e testes unitários | Conferência manual do dia `15/03/2008` sem `pandas` (`~10⁻¹⁴ kWh` de diferença) e execução de `tests/test_data_prep.py` (6 testes aprovados) |
| P2 (Cainã) | Atributos e treinamento (`src/train.py`, `models/linear.joblib`, `models/ridge.joblib`, `tests/test_train.py`) | Python, `scikit-learn`, `joblib`, `pytest` e apoio de IDE/assistente de código | Engenharia de atributos causal, pipelines sem vazamento, seleção de `alpha` no Ridge e salvamento dos modelos | Registro da grade e RMSE de validação no `README.md` (`alpha=10`) e execução de `tests/test_train.py` (34 testes aprovados) |
| P3 (Gisele) | Inferência e avaliação (`src/prediction.py`, `results/`, `tests/test_prediction.py`) | Python, `pandas`, `scikit-learn`, `matplotlib`, `pytest` e assistente de IA (Antigravity / Gemini) | Implementação e alinhamento contratual de `prever_periodo`, `calcular_metricas`, `avaliar_experimentos`, gráficos sem ligação de lacunas e testes | Execução de `python -m src.prediction` (184 linhas em `previsoes_teste.csv`, `metricas.csv` com `n_dias=128`), inspeção visual dos gráficos e 12 testes aprovados em `tests/test_prediction.py` |
| P4 (José Humberto) | Interface Streamlit (`app.py`, `tests/test_app.py`) | Python, `streamlit`, `matplotlib`, `pytest` e apoio de IDE/assistente de código | Construção das três abas (`Série histórica`, `Previsão`, `Histórico`), gráficos, `st.session_state` e exportação CSV | Verificação de validação de datas (`validar_intervalo_teste`), exibição de janela de 7 dias e 2 testes aprovados em `tests/test_app.py` |
| P5 (Railton) | Persistência, integração e documentação (`src/storage.py`, `tests/test_storage.py`, `.gitignore`, `.gitattributes`, `requirements.txt`, `README.md`, `DADOS.md`, `USO_DE_FERRAMENTAS.md`) | Git, Python venv/`pip`, `pytest` e assistente de IA (Antigravity / Gemini) | Estruturação do repositório, persistência atômica (`salvar_execucao`, `listar_execucoes`), consolidação das evidências e revisão documental | Revisão contra contratos de `Tema 6.txt` e `IA_Trabalho_Final.pdf`; conferência de paridade, persistência e execução completa de `python -m pytest -v` (60 testes aprovados) |
