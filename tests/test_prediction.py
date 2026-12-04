from pathlib import Path
import matplotlib
import numpy as np
import pandas as pd
import pytest


matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.prediction import (
    COLUNAS_HISTORICO,
    analisar_extrapolacao_e_erros,
    calcular_metricas_comparativas,
    carregar_historico_previsoes,
    carregar_modelos,
    executar_experimento_p3,
    extrair_limites_treino,
    plotar_previsoes,
    plotar_residuos,
    preparar_avaliacao_teste,
    prever_consumo,
    prever_periodo,
    prever_proximo_dia,
    registrar_historico_previsao,
    validar_historico_suficiente,
)

from src.train import criar_atributos, treinar_e_salvar


@pytest.fixture
def serie_completa_sintetica() -> pd.DataFrame:
    """Série cobrindo fim de 2008 (treino), val (jan-jun/09) e 46 dias de teste."""
    datas = pd.date_range("2008-12-01", "2009-08-15", freq="D")
    valores = [
        20.0 + (i % 7) * 1.5 + (0.02 * i)
        for i in range(len(datas))
    ]
    return pd.DataFrame(
        {
            "data": datas,
            "kwh": valores,
            "medicoes_validas": 1440,
            "valido": True,
        }
    )
    
@pytest.fixture
def ambiente_treinado(
    tmp_path: Path, serie_completa_sintetica: pd.DataFrame
) -> tuple[Path, Path, pd.DataFrame]:
    """Salva CSV sintético e modelos treinados isolados em tmp_path."""
    caminho_csv = tmp_path / "dados_diarios.csv"
    pasta_modelos = tmp_path / "models"
    serie_completa_sintetica.to_csv(caminho_csv, index=False)
    treinar_e_salvar(caminho_csv=caminho_csv, pasta_modelos=pasta_modelos)
    return caminho_csv, pasta_modelos, serie_completa_sintetica

def test_carregar_modelos_inexistente_falha(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="não encontrado"):
        carregar_modelos(tmp_path)
        

def test_validar_historico_insuficiente_curto() -> None:
    curto = pd.DataFrame(
        {
            "data": pd.date_range("2009-07-01", periods=7, freq="D"),
            "kwh": [10.0] * 7,
            "valido": True,
        }
    )
    with pytest.raises(ValueError, match="Histórico insuficiente"):
        validar_historico_suficiente(curto)
        
        
def test_validar_historico_com_lacuna_nos_7_dias() -> None:
    df = pd.DataFrame(
        {
            "data": pd.date_range("2009-07-01", periods=10, freq="D"),
            "kwh": [15.0 + i for i in range(10)],
            "valido": True,
        }
    )
    df.loc[5, "valido"] = False
    df.loc[5, "kwh"] = float("nan")

    with pytest.raises(ValueError, match="Histórico insuficiente"):
        validar_historico_suficiente(df, data_alvo="2009-07-09")
        
        
def test_prever_proximo_dia_recusa_horizonte_maior_que_um_dia(
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
) -> None:
    _, pasta_modelos, serie = ambiente_treinado
    historico = serie.iloc[:40].copy()
    ultima = historico["data"].max()

    with pytest.raises(ValueError, match="dia anterior"):
        prever_proximo_dia(
            historico,
            data_alvo=ultima + pd.Timedelta(days=2),
            pasta_modelos=pasta_modelos,
        )
        
        
def test_prever_proximo_dia_sem_vazamento_e_com_alerta_extrapolacao(
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
) -> None:
    _, pasta_modelos, serie = ambiente_treinado
    atributos = criar_atributos(serie)
    limites = extrair_limites_treino(atributos)

    alvo = "2009-07-10"
    historico_ate_vespera = serie.loc[serie["data"] < alvo].copy()
    prev_futura = prever_proximo_dia(
        historico_ate_vespera,
        data_alvo=alvo,
        pasta_modelos=pasta_modelos,
        limites_treino=limites,
    )

    serie_adulterada = serie.copy(deep=True)
    serie_adulterada.loc[serie_adulterada["data"] >= alvo, "kwh"] = 9999.0
    prev_adulterada = prever_proximo_dia(
        serie_adulterada,
        data_alvo=alvo,
        pasta_modelos=pasta_modelos,
        limites_treino=limites,
    )
    for chave in ("pred_linear", "pred_ridge", "pred_persistencia"):
        assert prev_futura[chave] == pytest.approx(prev_adulterada[chave])

    historico_extremo = historico_ate_vespera.copy(deep=True)
    historico_extremo.iloc[-1, historico_extremo.columns.get_loc("kwh")] = 500.0
    prev_extremo = prever_proximo_dia(
        historico_extremo,
        data_alvo=alvo,
        pasta_modelos=pasta_modelos,
        limites_treino=limites,
    )
    assert "lag_1=" in prev_extremo["alerta_extrapolacao"]
    
    
def test_prever_periodo_retorna_esquema_da_interface_e_recusa_lacuna(
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
) -> None:
    caminho_csv, pasta_modelos, serie = ambiente_treinado
    serie_com_lacuna = serie.copy()
    data_lacuna = pd.Timestamp("2009-07-07")
    serie_com_lacuna.loc[serie_com_lacuna["data"] == data_lacuna, "valido"] = False
    serie_com_lacuna.loc[serie_com_lacuna["data"] == data_lacuna, "kwh"] = np.nan
    serie_com_lacuna.to_csv(caminho_csv, index=False)

    resultados = prever_periodo(
        "2009-07-10",
        "2009-07-15",
        caminho_csv=caminho_csv,
        pasta_modelos=pasta_modelos,
    )

    assert list(resultados.columns) == [
        "data",
        "observado",
        "prev_linear",
        "prev_ridge",
        "prev_ingenuo",
        "erro",
    ]
    assert len(resultados) == 6
    assert "Histórico insuficiente" in resultados.loc[0, "erro"]
    assert pd.isna(resultados.loc[0, "prev_ridge"])
    assert pd.notna(resultados.loc[0, "observado"])
    assert resultados.loc[5, "erro"] == ""
    assert pd.notna(resultados.loc[5, "prev_ridge"])
    referencia = prever_proximo_dia(
        serie_com_lacuna.loc[serie_com_lacuna["data"] < "2009-07-15"],
        data_alvo="2009-07-15",
        pasta_modelos=pasta_modelos,
    )
    assert resultados.loc[5, "prev_ridge"] == pytest.approx(referencia["pred_ridge"])


def test_preparar_avaliacao_e_metricas_equivalentes(
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
) -> None:
    caminho_csv, pasta_modelos, _ = ambiente_treinado
    df_av, _ = preparar_avaliacao_teste(
        caminho_csv=caminho_csv, pasta_modelos=pasta_modelos
    )
    assert len(df_av) == 46
    assert df_av["data"].min() == pd.Timestamp("2009-07-01")
    assert df_av["pred_persistencia"].iloc[0] == pytest.approx(df_av["lag_1"].iloc[0])

    metricas = calcular_metricas_comparativas(df_av)
    assert set(metricas["modelo"]) == {"linear", "ridge", "persistencia"}
    assert (metricas["n_amostras"] == 46).all()

    erro_pers = df_av["kwh"] - df_av["pred_persistencia"]
    linha_pers = metricas.loc[metricas["modelo"] == "persistencia"].iloc[0]
    assert linha_pers["mae_kwh"] == pytest.approx(np.mean(np.abs(erro_pers)))
    assert linha_pers["rmse_kwh"] == pytest.approx(np.sqrt(np.mean(erro_pers**2)))
    

def test_calcular_metricas_rejeita_nan_e_vazio() -> None:
    with pytest.raises(ValueError, match="vazio"):
        calcular_metricas_comparativas(pd.DataFrame())

    df_nan = pd.DataFrame(
        {
            "kwh": [10.0, np.nan],
            "pred_linear": [10.0, 11.0],
            "pred_ridge": [10.0, 11.0],
            "pred_persistencia": [10.0, 11.0],
        }
    )
    with pytest.raises(ValueError, match="NaNs"):
        calcular_metricas_comparativas(df_nan)
        
        
def test_graficos_e_validacao_minima_30_dias(
    tmp_path: Path, ambiente_treinado: tuple[Path, Path, pd.DataFrame]
) -> None:
    caminho_csv, pasta_modelos, _ = ambiente_treinado
    df_av, _ = preparar_avaliacao_teste(
        caminho_csv=caminho_csv, pasta_modelos=pasta_modelos
    )

    with pytest.raises(ValueError, match="ao menos 30 dias"):
        plotar_previsoes(df_av, janela_dias=29)

    with pytest.raises(ValueError, match="ao menos 30 dias"):
        plotar_previsoes(df_av.head(20), janela_dias=30)

    arq_prev = tmp_path / "prev.png"
    arq_res = tmp_path / "res.png"
    fig1 = plotar_previsoes(df_av, janela_dias=30, caminho_saida=arq_prev)
    fig2 = plotar_residuos(df_av, caminho_saida=arq_res)
    plt.close(fig1)
    plt.close(fig2)

    assert arq_prev.is_file() and arq_prev.stat().st_size > 0
    assert arq_res.is_file() and arq_res.stat().st_size > 0
    
    
def test_historico_previsao_anexa_sem_sobrescrever(tmp_path: Path) -> None:
    arq_hist = tmp_path / "historico.csv"
    vazio = carregar_historico_previsoes(arq_hist)
    assert list(vazio.columns) == COLUNAS_HISTORICO
    assert vazio.empty

    reg1 = {
        "data_alvo": "2009-07-01",
        "kwh_real": 20.0,
        "pred_linear": 19.5,
        "pred_ridge": 19.8,
        "pred_persistencia": 19.0,
        "lag_1": 19.0,
        "lag_2": 18.5,
        "lag_7": 21.0,
        "media_7d": 19.7,
        "alerta_extrapolacao": "",
    }
    reg2 = {**reg1, "data_alvo": "2009-07-02", "kwh_real": None}

    registrar_historico_previsao(reg1, arq_hist)
    registrar_historico_previsao(reg2, arq_hist)

    lido = carregar_historico_previsoes(arq_hist)
    assert len(lido) == 2
    assert lido["data_alvo"].tolist() == ["2009-07-01", "2009-07-02"]
    
    
def test_executar_experimento_p3_gera_artefatos_e_diagnostico(
    tmp_path: Path, ambiente_treinado: tuple[Path, Path, pd.DataFrame]
) -> None:
    caminho_csv, pasta_modelos, _ = ambiente_treinado
    pasta_resultados = tmp_path / "results"

    df_av, metricas, diagnostico = executar_experimento_p3(
        caminho_csv=caminho_csv,
        pasta_modelos=pasta_modelos,
        pasta_resultados=pasta_resultados,
    )

    assert len(df_av) == 46
    assert len(metricas) == 3
    assert "limites_treino" in diagnostico
    assert {p.name for p in pasta_resultados.iterdir()} == {
        "metricas_teste.csv",
        "previsoes_teste.csv",
        "grafico_previsoes_teste.png",
        "grafico_residuos_teste.png",
    }
    
