from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import TEST_END, TEST_START
from src.prediction import (
    COLUNAS_METRICAS,
    COLUNAS_PREVISAO,
    COLUNAS_PREVISOES_TESTE,
    analisar_extrapolacao_e_erros,
    avaliar_experimentos,
    calcular_metricas,
    carregar_modelos,
    plotar_comparacao,
    plotar_residuos,
    prever_periodo,
)
from src.train import criar_atributos, treinar_e_salvar


@pytest.fixture
def serie_completa_sintetica() -> pd.DataFrame:
    """Série contínua cobrindo fim de 2008 (treino), val (2009 S1) e todo o teste (2009 S2)."""
    datas = pd.date_range("2008-12-01", TEST_END, freq="D")
    valores = [20.0 + (i % 7) * 1.5 + (0.02 * i) for i in range(len(datas))]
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


@pytest.mark.parametrize(
    "inicio,fim",
    [
        ("2009-07-10", "2009-07-05"),
        ("data-invalida", "2009-07-05"),
        ("2009-07-01", "05/07/2009"),
        ("2009-06-30", "2009-07-05"),
        ("2009-12-25", "2010-01-01"),
    ],
)
def test_prever_periodo_rejeita_datas_invalidas_ou_fora_do_teste(
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
    inicio: str,
    fim: str,
) -> None:
    caminho_csv, pasta_modelos, _ = ambiente_treinado
    with pytest.raises(ValueError):
        prever_periodo(
            inicio,
            fim,
            caminho_csv=caminho_csv,
            pasta_modelos=pasta_modelos,
        )


def test_prever_periodo_recusa_historico_insuficiente_e_preserva_observado(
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

    assert list(resultados.columns) == COLUNAS_PREVISAO
    assert len(resultados) == 6
    # 2009-07-10 tem 2009-07-07 nos 7 dias anteriores -> recusado, mas observado preservado
    assert "Histórico insuficiente" in resultados.loc[0, "erro"]
    assert pd.isna(resultados.loc[0, "prev_linear"])
    assert pd.isna(resultados.loc[0, "prev_ridge"])
    assert pd.isna(resultados.loc[0, "prev_ingenuo"])
    assert pd.notna(resultados.loc[0, "observado"])
    # 2009-07-15 já possui 7 dias válidos consecutivos (07-08 a 07-14)
    assert resultados.loc[5, "erro"] == ""
    assert pd.notna(resultados.loc[5, "prev_ridge"])


def test_prever_periodo_preve_dia_sem_observado_com_historico_valido(
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
) -> None:
    caminho_csv, pasta_modelos, serie = ambiente_treinado
    serie_sem_obs = serie.copy()
    alvo = pd.Timestamp("2009-07-20")
    serie_sem_obs.loc[serie_sem_obs["data"] == alvo, "valido"] = False
    serie_sem_obs.loc[serie_sem_obs["data"] == alvo, "kwh"] = np.nan
    serie_sem_obs.to_csv(caminho_csv, index=False)

    resultado = prever_periodo(
        "2009-07-20",
        "2009-07-20",
        caminho_csv=caminho_csv,
        pasta_modelos=pasta_modelos,
    )

    assert len(resultado) == 1
    assert resultado.loc[0, "data"] == "2009-07-20"
    assert pd.isna(resultado.loc[0, "observado"])
    assert resultado.loc[0, "erro"] == ""
    assert pd.notna(resultado.loc[0, "prev_linear"])
    assert pd.notna(resultado.loc[0, "prev_ridge"])
    assert pd.notna(resultado.loc[0, "prev_ingenuo"])


def test_prever_periodo_sem_vazamento_temporal(
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
    tmp_path: Path,
) -> None:
    caminho_csv, pasta_modelos, serie = ambiente_treinado
    original = prever_periodo(
        "2009-07-10",
        "2009-07-10",
        caminho_csv=caminho_csv,
        pasta_modelos=pasta_modelos,
    )

    serie_adulterada = serie.copy()
    serie_adulterada.loc[serie_adulterada["data"] >= "2009-07-10", "kwh"] = 9999.0
    csv_adulterado = tmp_path / "adulterado.csv"
    serie_adulterada.to_csv(csv_adulterado, index=False)

    adulterado = prever_periodo(
        "2009-07-10",
        "2009-07-10",
        caminho_csv=csv_adulterado,
        pasta_modelos=pasta_modelos,
    )

    for col in ("prev_linear", "prev_ridge", "prev_ingenuo"):
        assert original.loc[0, col] == pytest.approx(adulterado.loc[0, col])


def test_calcular_metricas_indisponivel_retorna_nan_e_n_dias_zero() -> None:
    sem_avaliaveis = pd.DataFrame(
        [
            {
                "data": "2009-07-01",
                "observado": np.nan,
                "prev_linear": 20.0,
                "prev_ridge": 20.1,
                "prev_ingenuo": 19.5,
                "erro": "",
            },
            {
                "data": "2009-07-02",
                "observado": 21.0,
                "prev_linear": np.nan,
                "prev_ridge": np.nan,
                "prev_ingenuo": np.nan,
                "erro": "Histórico insuficiente",
            },
        ]
    )
    metricas = calcular_metricas(sem_avaliaveis)
    assert list(metricas.columns) == COLUNAS_METRICAS
    assert metricas["modelo"].tolist() == ["linear", "ridge", "ingenuo"]
    assert (metricas["n_dias"] == 0).all()
    assert metricas["mae"].isna().all()
    assert metricas["rmse"].isna().all()


def test_plotar_comparacao_exige_30_dias_e_preserva_lacunas(
    tmp_path: Path,
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
) -> None:
    caminho_csv, pasta_modelos, serie = ambiente_treinado
    serie_com_lacuna = serie.copy()
    serie_com_lacuna.loc[
        serie_com_lacuna["data"] == pd.Timestamp("2009-07-10"), ["valido", "kwh"]
    ] = [False, np.nan]
    serie_com_lacuna.to_csv(caminho_csv, index=False)

    prevs = prever_periodo(
        "2009-07-01",
        "2009-08-15",
        caminho_csv=caminho_csv,
        pasta_modelos=pasta_modelos,
    )
    prevs["residuo_linear"] = prevs["observado"] - prevs["prev_linear"]
    prevs["residuo_ridge"] = prevs["observado"] - prevs["prev_ridge"]
    prevs["residuo_ingenuo"] = prevs["observado"] - prevs["prev_ingenuo"]

    with pytest.raises(ValueError, match="ao menos 30 dias"):
        plotar_comparacao(prevs, janela_dias=29)

    with pytest.raises(ValueError, match="ao menos 30 dias"):
        plotar_comparacao(prevs.head(20), janela_dias=30)

    arq_comp = tmp_path / "comparacao.png"
    arq_res = tmp_path / "residuos.png"
    fig_comp = plotar_comparacao(
        prevs,
        janela_dias=30,
        inicio_janela="2009-07-01",
        caminho_saida=arq_comp,
    )
    y_obs = fig_comp.axes[0].lines[0].get_ydata()
    y_ridge = fig_comp.axes[0].lines[2].get_ydata()
    assert len(y_obs) == 30
    assert np.isnan(y_obs).any()
    assert np.isnan(y_ridge).any()

    fig_res = plotar_residuos(prevs, caminho_saida=arq_res)
    plt.close(fig_comp)
    plt.close(fig_res)

    assert arq_comp.is_file() and arq_comp.stat().st_size > 0
    assert arq_res.is_file() and arq_res.stat().st_size > 0


def test_avaliar_experimentos_gera_artefatos_e_paridade(
    tmp_path: Path,
    ambiente_treinado: tuple[Path, Path, pd.DataFrame],
) -> None:
    caminho_csv, pasta_modelos, serie = ambiente_treinado
    serie_mista = serie.copy()
    # Um dia sem observado (mas previsível) e um dia com lacuna causando recusa nos 7 seguintes
    serie_mista.loc[serie_mista["data"] == pd.Timestamp("2009-07-10"), ["valido", "kwh"]] = [
        False,
        np.nan,
    ]
    serie_mista.to_csv(caminho_csv, index=False)

    pasta_resultados = tmp_path / "results"
    metricas = avaliar_experimentos(
        caminho_csv=caminho_csv,
        pasta_modelos=pasta_modelos,
        pasta_resultados=pasta_resultados,
    )

    assert {p.name for p in pasta_resultados.iterdir()} == {
        "metricas.csv",
        "previsoes_teste.csv",
        "comparacao.png",
        "residuos.png",
    }

    assert list(metricas.columns) == COLUNAS_METRICAS
    assert metricas["modelo"].tolist() == ["linear", "ridge", "ingenuo"]
    # 184 dias no teste: 1 dia sem observado (07-10) + 7 dias recusados (07-11..07-17) -> 176 avaliáveis
    assert (metricas["n_dias"] == 176).all()

    prevs_csv = pd.read_csv(pasta_resultados / "previsoes_teste.csv", keep_default_na=True)
    assert list(prevs_csv.columns) == COLUNAS_PREVISOES_TESTE
    assert len(prevs_csv) == 184

    # Paridade direta com prever_periodo
    direto = prever_periodo(
        TEST_START,
        TEST_END,
        caminho_csv=caminho_csv,
        pasta_modelos=pasta_modelos,
    )
    pd.testing.assert_series_equal(prevs_csv["data"], direto["data"])
    np.testing.assert_allclose(
        prevs_csv["prev_ridge"].to_numpy(),
        direto["prev_ridge"].to_numpy(),
        atol=1e-6,
        equal_nan=True,
    )

    # Dia 2009-07-10 tem previsão sem observado -> resíduo vazio (NaN)
    linha_sem_obs = prevs_csv.loc[prevs_csv["data"] == "2009-07-10"].iloc[0]
    assert pd.isna(linha_sem_obs["observado"])
    assert pd.notna(linha_sem_obs["prev_ridge"])
    assert pd.isna(linha_sem_obs["residuo_ridge"])

    # Dia 2009-07-11 tem observado válido, mas histórico insuficiente -> erro preenchido e resíduo vazio
    linha_recusa = prevs_csv.loc[prevs_csv["data"] == "2009-07-11"].iloc[0]
    assert pd.notna(linha_recusa["observado"])
    assert pd.isna(linha_recusa["prev_ridge"])
    assert isinstance(linha_recusa["erro"], str) and "Histórico insuficiente" in linha_recusa["erro"]
    assert pd.isna(linha_recusa["residuo_ridge"])

    atributos = criar_atributos(serie_mista)
    diag = analisar_extrapolacao_e_erros(atributos, prevs_csv)
    assert diag["total_dias_teste"] == 184
    assert diag["dias_previsiveis"] == 177
    assert diag["dias_avaliaveis"] == 176
