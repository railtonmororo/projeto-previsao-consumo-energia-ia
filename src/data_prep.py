import hashlib
import zipfile

import numpy as np
import pandas as pd

from src.config import (ARQUIVO_INTERNO, COLUNAS_FONTE, DATA_PROCESSED, DATA_RAW,
                        FIM_RECORTE, INICIO_RECORTE, MINUTOS_DIA)


def agregar_dias(df_minutos):
    medicoes = df_minutos[COLUNAS_FONTE].copy()
    contagens = {"registros_lidos": len(medicoes)}
    data_hora_texto = medicoes["Date"].astype(str).str.strip() + " " + medicoes["Time"].astype(str).str.strip()
    data_hora = pd.to_datetime(data_hora_texto, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    potencia_kw = pd.to_numeric(medicoes["Global_active_power"], errors="coerce").astype(float)
    potencia_kw = potencia_kw.where(np.isfinite(potencia_kw) & (potencia_kw >= 0))
    minutos = pd.DataFrame({"data_hora": data_hora, "potencia_kw": potencia_kw})

    contagens["timestamp_invalido"] = int(minutos["data_hora"].isna().sum())
    minutos = minutos[minutos["data_hora"].notna()]

    inicio_recorte = pd.Timestamp(INICIO_RECORTE)
    dia_depois_do_fim = pd.Timestamp(FIM_RECORTE) + pd.Timedelta(days=1)
    esta_no_recorte = (minutos["data_hora"] >= inicio_recorte) & (minutos["data_hora"] < dia_depois_do_fim)
    contagens["fora_do_recorte"] = int((~esta_no_recorte).sum())
    minutos = minutos[esta_no_recorte]

    minuto_redondo = minutos["data_hora"] == minutos["data_hora"].dt.floor("min")
    contagens["fora_da_grade"] = int((~minuto_redondo).sum())
    minutos = minutos[minuto_redondo]

    contagens["potencia_invalida"] = int(minutos["potencia_kw"].isna().sum())

    total_antes_de_limpar = len(minutos)
    minutos = minutos.drop_duplicates(["data_hora", "potencia_kw"])
    contagens["duplicatas_identicas"] = total_antes_de_limpar - len(minutos)

    minuto_com_conflito = minutos["data_hora"].duplicated(keep=False)
    contagens["minutos_conflitantes"] = int(minutos.loc[minuto_com_conflito, "data_hora"].nunique())
    minutos.loc[minuto_com_conflito, "potencia_kw"] = np.nan
    minutos = minutos.drop_duplicates("data_hora")

    minutos["dia"] = minutos["data_hora"].dt.normalize()
    resumo_por_dia = minutos.groupby("dia").agg(
        minutos_registrados=("data_hora", "size"),
        medicoes_validas=("potencia_kw", "count"),
        soma_potencia_kw=("potencia_kw", "sum"),
    )
    calendario_completo = pd.date_range(INICIO_RECORTE, FIM_RECORTE, freq="D", name="dia")
    resumo_por_dia = resumo_por_dia.reindex(calendario_completo)
    resumo_por_dia["minutos_registrados"] = resumo_por_dia["minutos_registrados"].fillna(0).astype(int)
    resumo_por_dia["medicoes_validas"] = resumo_por_dia["medicoes_validas"].fillna(0).astype(int)
    resumo_por_dia["valido"] = ((resumo_por_dia["minutos_registrados"] == MINUTOS_DIA)
                                & (resumo_por_dia["medicoes_validas"] == MINUTOS_DIA))
    resumo_por_dia["kwh"] = (resumo_por_dia["soma_potencia_kw"] / 60).where(resumo_por_dia["valido"])

    dados_diarios = resumo_por_dia.reset_index().rename(columns={"dia": "data"})
    dados_diarios = dados_diarios[["data", "kwh", "medicoes_validas", "valido"]]
    dados_diarios["data"] = dados_diarios["data"].dt.strftime("%Y-%m-%d")

    contagens["minutos_usados"] = len(minutos)
    contagens["dias_calendario"] = len(dados_diarios)
    contagens["dias_validos"] = int(dados_diarios["valido"].sum())
    contagens["dias_invalidos"] = int((~dados_diarios["valido"]).sum())
    contagens["dias_sem_registro"] = int((resumo_por_dia["minutos_registrados"] == 0).sum())
    dados_diarios.attrs["contagens"] = contagens
    return dados_diarios


def calcular_sha256(caminho_arquivo):
    hash_sha256 = hashlib.sha256()
    with open(caminho_arquivo, "rb") as arquivo:
        for pedaco in iter(lambda: arquivo.read(1 << 20), b""):
            hash_sha256.update(pedaco)
    return hash_sha256.hexdigest()


def preparar_dados_diarios(caminho_entrada=DATA_RAW, caminho_saida=DATA_PROCESSED):
    print(f"SHA-256 do ZIP: {calcular_sha256(caminho_entrada)}")
    with zipfile.ZipFile(caminho_entrada) as arquivo_zip, arquivo_zip.open(ARQUIVO_INTERNO) as arquivo_txt:
        medicoes_brutas = pd.read_csv(arquivo_txt, sep=";", usecols=COLUNAS_FONTE, dtype=str, keep_default_na=False)
    dados_diarios = agregar_dias(medicoes_brutas)
    for nome_contagem, quantidade in dados_diarios.attrs["contagens"].items():
        print(f"{nome_contagem}: {quantidade}")
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    dados_diarios.to_csv(caminho_saida, index=False, encoding="utf-8")
    print(f"CSV salvo em {caminho_saida}")
    return dados_diarios


def ler_dados_diarios(caminho_csv=DATA_PROCESSED):
    dados_diarios = pd.read_csv(caminho_csv, dtype={"data": str})
    texto_para_booleano = {True: True, False: False, "True": True, "False": False}
    dados_diarios["valido"] = dados_diarios["valido"].map(texto_para_booleano)
    return dados_diarios


if __name__ == "__main__":
    preparar_dados_diarios()
