# DADOS

## Identificação da Base Externa

- **Nome da base:** *Individual Household Electric Power Consumption*
- **Responsáveis / Autores:** Georges Hebrail e Alice Berard (EDF R&D, Clamart, França) — disponibilizada pelo *UCI Machine Learning Repository*
- **URL de acesso:** https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
- **Data de obtenção:** `01/12/2026`
- **Licença / Condições de uso:** Creative Commons Attribution 4.0 International (**CC BY 4.0**), permitindo uso e redistribuição mediante atribuição à fonte.
- **Arquivo fonte:** `individual+household+electric+power+consumption.zip` (`20.640.916` bytes; não versionado em `data/raw/`), contendo internamente `household_power_consumption.txt`.
- **SHA-256 do ZIP oficial:** `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`

## Escopo e Dicionário de Atributos

O arquivo bruto é separado por ponto e vírgula (`;`), com data no formato `dd/mm/aaaa`, hora em `HH:MM:SS` e marcador de ausência `?` (convertido em `NaN`). O recorte utilizado abrange de **01/01/2007 a 31/12/2009** (**1.096 dias** de calendário) de uma única residência na França.

### Atributos selecionados da fonte (`household_power_consumption.txt`)

| Atributo | Tipo / Formato | Unidade | Descrição |
| :--- | :--- | :--- | :--- |
| `Date` | Texto (`dd/mm/aaaa`) | — | Data da medição por minuto |
| `Time` | Texto (`HH:MM:SS`) | — | Horário da medição por minuto |
| `Global_active_power` | Numérico (`float`, `?` = ausência) | kW | Potência ativa global média por minuto da residência |

### Atributos do conjunto tratado (`data/dados_diarios.csv`)

| Atributo | Tipo / Formato | Unidade | Descrição |
| :--- | :--- | :--- | :--- |
| `data` | Texto ISO (`YYYY-MM-DD`) | — | Data do calendário contínuo (1.096 linhas em ordem cronológica) |
| `kwh` | Numérico (`float` ou vazio) | kWh | Energia diária consumida ($\sum \text{kW} \div 60$); vazio (`NaN`) quando `valido = False` |
| `medicoes_validas` | Inteiro (`0` a `1440`) | minutos | Quantidade de minutos distintos com potência válida no dia |
| `valido` | Booleano (`True` / `False`) | — | Indica se o dia possui os 1.440 minutos distintos e todos com potência válida |

> Para leitura tipada em Python, utilizar `ler_dados_diarios()` em `src/data_prep.py` (ou `carregar_dados_diarios()` em `src/train.py`), que interpretam explicitamente `"True"`/`"False"` sem aplicar `bool()` diretamente sobre strings.

## Procedimento de Preparação e Reprodução do Recorte

Executado por `python -m src.data_prep` (`src/data_prep.py`):

1. Leitura exclusiva das colunas `Date`, `Time` e `Global_active_power` diretamente do ZIP oficial.
2. Conversão de `Date` + `Time` para timestamp (`dd/mm/aaaa HH:MM:SS`), descartando timestamps inválidos, fora do recorte `2007-01-01`–`2009-12-31` ou fora da grade exata de minutos (segundos ≠ `00`).
3. Conversão de `Global_active_power` para `float`, marcando `?`, valores não finitos ou negativos como `NaN`.
4. Remoção de duplicatas idênticas de `(data_hora, potencia_kw)` e invalidação integral de minutos com valores conflitantes, evitando somar qualquer minuto duas vezes.
5. Conversão para energia diária em kWh: soma das potências válidas de cada minuto (kW) dividida por `60`. Apenas dias com os `1.440` minutos distintos esperados e todos com potência válida recebem `valido = True` e `kwh` preenchido (nunca somas parciais).
6. Reindexação do calendário completo de **1.096 dias**, preservando dias ausentes ou inválidos com `kwh` vazio (`NaN`) e `medicoes_validas` correspondente.

## Contagens do Recorte (saída de `python -m src.data_prep`)

| Indicador | Quantidade |
| :--- | ---: |
| Registros lidos no arquivo bruto | 2.075.259 |
| Timestamps inválidos | 0 |
| Registros fora do recorte (`2007`–`2009`) | 497.019 |
| Registros fora da grade de minutos | 0 |
| Medições com potência inválida (`?`, negativa ou não finita) | 8.346 |
| Duplicatas idênticas removidas | 0 |
| Minutos conflitantes invalidados | 0 |
| Minutos usados no recorte (`1.096 × 1.440`) | 1.578.240 |
| Dias no calendário completo | 1.096 |
| Dias válidos (`1.440` medições válidas) | 1.041 |
| Dias inválidos (`kwh = NaN`) | 55 |
| Dias sem nenhum registro | 0 |

Os 55 dias inválidos decorrem exclusivamente das 8.346 medições com potência ausente (`?`), preservadas como lacunas (`NaN`) em `data/dados_diarios.csv`.

## Verificações de Qualidade e Reprodução

- **Testes automatizados (`tests/test_data_prep.py`):** validam que 1.440 minutos a `1 kW` resultam em `24 kWh`, dia incompleto é marcado como inválido, duplicata não transforma dia incompleto em válido, minuto com valores conflitantes invalida o dia, `?` e potência negativa invalidam o minuto, e dia ausente permanece no calendário reindexado.
- **Conferência manual independente:** para o dia `15/03/2008`, somando diretamente as `1.440` medições em `household_power_consumption.txt` (sem `pandas`) e dividindo por `60`, obteve-se `26,271666666666682 kWh`, contra `26,271666666666665 kWh` em `data/dados_diarios.csv` (diferença absoluta `~10⁻¹⁴ kWh`, muito abaixo da tolerância de `10⁻⁶ kWh`).
- **Validação em clone limpo:** clonar o repositório em outro computador, criar o ambiente virtual e instalar `requirements.txt`, colocar o ZIP oficial em `data/raw/`, conferir o SHA-256 e executar `python -m src.data_prep` e `python -m pytest`, verificando a reprodução integral das contagens acima.
