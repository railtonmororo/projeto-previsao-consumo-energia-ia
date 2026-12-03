# Uso de Ferramentas e Assistentes

Registro transparente das ferramentas de apoio (incluindo assistentes de IA, linters, IDEs e utilitários) utilizadas durante o desenvolvimento do projeto, conforme responsabilidade de cada integrante.

| Integrante | Etapa / Arquivo | Ferramenta Utilizada | Finalidade | Validação / Conferência Realizada |
| :--- | :--- | :--- | :--- | :--- |
| P5 | Setup inicial do repositório (`.gitignore`, `.gitattributes`, `requirements.txt`, `README.md`) | Git, Python venv / pip | Estruturação inicial, controle de versão e gerenciamento de dependências | Conferência com a estrutura e contratos do `Tema 6.txt` e validação de instalação em `.venv` |
| P5 | Persistência e testes (`src/storage.py`, `tests/test_storage.py`) e revisão do `README.md` | Assistente de IA (Antigravity / Gemini) e `pytest` | Implementação de `salvar_execucao` e `listar_execucoes`, criação dos testes unitários e adequação do `README.md` aos requisitos | Revisão manual contra os contratos do `Tema 6.txt` e `IA Trabalho Final.pdf`; execução de `python -m pytest -v` (46 testes aprovados) |
