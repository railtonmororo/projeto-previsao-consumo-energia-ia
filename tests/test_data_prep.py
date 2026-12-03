import pandas as pd

from src.data_prep import agregar_dias


def criar_minutos(dia_inicial, quantidade_minutos, potencia_kw="1.000"):
    horarios = pd.date_range(dia_inicial, periods=quantidade_minutos, freq="min")
    return pd.DataFrame({"Date": horarios.strftime("%d/%m/%Y"), "Time": horarios.strftime("%H:%M:%S"),
                         "Global_active_power": potencia_kw})


def pegar_dia(dados_diarios, dia):
    return dados_diarios[dados_diarios["data"] == dia].iloc[0]


def test_dia_completo_1kw_da_24kwh():
    dia = pegar_dia(agregar_dias(criar_minutos("2007-01-01", 1440)), "2007-01-01")
    assert dia["valido"]
    assert abs(dia["kwh"] - 24) < 1e-9
    assert dia["medicoes_validas"] == 1440


def test_dia_incompleto_invalido():
    dia = pegar_dia(agregar_dias(criar_minutos("2007-01-01", 1439)), "2007-01-01")
    assert not dia["valido"]
    assert pd.isna(dia["kwh"])


def test_duplicata_nao_completa_dia():
    minutos = criar_minutos("2007-01-01", 1439)
    minutos_com_repetido = pd.concat([minutos, minutos.iloc[[0]]], ignore_index=True)
    dia = pegar_dia(agregar_dias(minutos_com_repetido), "2007-01-01")
    assert not dia["valido"]
    assert dia["medicoes_validas"] == 1439


def test_duplicata_conflitante_invalida_minuto():
    minutos = criar_minutos("2007-01-01", 1440)
    minuto_com_outro_valor = minutos.iloc[[5]].assign(Global_active_power="2.000")
    dia = pegar_dia(agregar_dias(pd.concat([minutos, minuto_com_outro_valor])), "2007-01-01")
    assert not dia["valido"]


def test_potencia_ausente_ou_negativa_invalida():
    minutos = criar_minutos("2007-01-01", 1440)
    minutos.loc[3, "Global_active_power"] = "?"
    assert not pegar_dia(agregar_dias(minutos), "2007-01-01")["valido"]
    minutos.loc[3, "Global_active_power"] = "-1"
    assert not pegar_dia(agregar_dias(minutos), "2007-01-01")["valido"]


def test_dia_ausente_fica_no_calendario():
    minutos_sem_dia_2 = pd.concat([criar_minutos("2007-01-01", 1440), criar_minutos("2007-01-03", 1440)])
    dados_diarios = agregar_dias(minutos_sem_dia_2)
    assert len(dados_diarios) == 1096
    dia_faltando = pegar_dia(dados_diarios, "2007-01-02")
    assert not dia_faltando["valido"] and pd.isna(dia_faltando["kwh"]) and dia_faltando["medicoes_validas"] == 0
    assert list(dados_diarios.columns) == ["data", "kwh", "medicoes_validas", "valido"]
