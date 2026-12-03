# DADOS

## De onde vem
A base é a "Individual household electric power consumption" da UCI: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
É de uma casa só, na França, com medição a cada minuto. A licença é CC BY 4.0, então dá pra usar e redistribuir desde que cite a fonte.
O ZIP é individual+household+electric+power+consumption.zip e o arquivo de dentro é household_power_consumption.txt. Ele fica em data/raw/ e não sobe pro Git.
SHA-256 do ZIP: 9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff (20.640.916 bytes, baixado em 01/12/2026)

## O que a gente usou
Só as colunas Date, Time e Global_active_power. O arquivo é separado por ponto e vírgula, a data vem como dd/mm/aaaa e a hora como HH:MM:SS. A potência tá em kW e quando falta vem um "?", que vira NaN.
Recorte: 01/01/2007 até 31/12/2009, ou seja 1.096 dias.

## Como foi tratado
1. Timestamp que não dá pra ler, que cai fora do recorte ou que não tá certinho no minuto (segundo diferente de 00) é jogado fora.
2. Potência vazia, "?", infinita ou negativa conta como inválida.
3. Se o mesmo minuto aparece repetido com o mesmo valor, fica só um. Se aparece com valores diferentes, o minuto inteiro vira inválido. Nenhum minuto é somado duas vezes.
4. Energia do dia em kWh = soma das potências dos minutos (kW) dividida por 60, porque cada minuto é 1/60 de hora.
5. O dia só é válido se tiver os 1.440 minutos e todos com potência válida. Se faltar um minuto que seja, o kwh fica vazio. Nada de usar soma parcial.
6. Depois reindexamos o calendário inteiro, então dia sem registro nenhum continua no CSV com kwh vazio e medicoes_validas 0.

## CSV gerado
Arquivo data/dados_diarios.csv com as colunas data, kwh, medicoes_validas e valido. São 1.096 linhas em ordem, data no formato YYYY-MM-DD, kwh em kWh sem arredondar. Pra ler o valido certinho use ler_dados_diarios() do data_prep, que converte o texto True/False pra booleano de verdade.

## Contagens
Rodando python -m src.data_prep sai isso aqui:

| item | quantidade |
|---|---|
| registros lidos | 2075259 |
| timestamp inválido | 0 |
| fora do recorte | 497019 |
| fora da grade de minutos | 0 |
| potência inválida | 8346 |
| duplicatas idênticas | 0 |
| minutos conflitantes | 0 |
| dias no calendário | 1096 |
| dias válidos | 1041 |
| dias inválidos | 55 |
| dias sem nenhum registro | 0 |
| minutos usados | 1578240 |

Ou seja, o arquivo tem todos os minutos de 2007 a 2009 (1.096 × 1.440 = 1.578.240), sem duplicata nem horário zoado. O problema são os 8.346 minutos com "?", que derrubam 55 dias. Esses dias ficam com kwh vazio no CSV.

## Testes
Os testes tão em tests/test_data_prep.py e rodam com python -m pytest. Eles conferem que 1.440 minutos a 1 kW dão 24 kWh, que dia incompleto é inválido, que duplicata não deixa um dia incompleto virar válido, que minuto com valores conflitantes derruba o dia, que "?" e potência negativa invalidam, e que dia ausente continua no calendário.

## Conferência manual
Escolher um dia válido, filtrar os 1.440 minutos dele no txt, somar a Global_active_power e dividir por 60. Tem que bater com o kwh do CSV com diferença menor que 0,000001.
Dia escolhido: 15/03/2008 | lendo o txt direto, sem pandas: 1.440 minutos, soma ÷ 60 = 26,271666666666682 kWh | valor no CSV: 26,271666666666665 kWh | diferença de uns 10⁻¹⁴, bem abaixo da tolerância, então bateu

## Validação em clone limpo
Clonar o repositório em outro PC, criar o ambiente virtual, instalar pelo requirements.txt, colocar o ZIP em data/raw/, conferir o SHA-256, rodar python -m src.data_prep e python -m pytest e ver se as contagens batem com essa tabela.
