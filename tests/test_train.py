"""Contratos dos atributos e do treinamento da P2, com dados sintéticos."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import FEATURES
from src.train import (
    ALPHAS_RIDGE, COLUNAS_CALENDARIO, COLUNAS_CONSUMO, _selecionar_alpha,
    carregar_dados_diarios, criar_atributos, treinar_e_salvar,
)


@pytest.fixture
def diario() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "data": pd.date_range("2008-01-01", periods=20, freq="D"),
            "kwh": [float(i) for i in range(1, 21)],
            "valido": True,
            "medicoes_validas": 1440,
        }
    )


def test_carregar_csv(tmp_path: Path) -> None:
    caminho = tmp_path / "diario.csv"
    caminho.write_text(
        "data,kwh,valido,extra\n2008-01-01,12.5,True,a\n"
        "2008-01-02,,False,b\n2008-01-03,3,tRuE,c\n",
        encoding="utf-8",
    )
    dados = carregar_dados_diarios(caminho)
    assert dados["data"].tolist() == list(pd.date_range("2008-01-01", periods=3))
    assert dados["valido"].tolist() == [True, False, True]
    assert dados["valido"].dtype == bool
    assert dados["kwh"].dtype == float
    assert dados.loc[0, "kwh"] == 12.5
    assert pd.isna(dados.loc[1, "kwh"])
    assert dados["extra"].tolist() == ["a", "b", "c"]


def test_atributos_e_preservacao(diario: pd.DataFrame) -> None:
    entrada = diario.copy()
    original = entrada.copy(deep=True)
    resultado = criar_atributos(entrada)
    pd.testing.assert_frame_equal(entrada, original)
    pd.testing.assert_frame_equal(resultado[diario.columns], diario)
    assert len(resultado) == len(diario)
    assert resultado.loc[7, FEATURES].tolist() == [7.0, 6.0, 1.0, 4.0, 1, 1]
    assert resultado.loc[:6, "media_7d"].isna().all()
    assert not resultado.loc[:6, "previsao_possivel"].any()
    assert resultado.loc[7:, "previsao_possivel"].all()
    assert resultado["previsao_possivel"].dtype == bool


def test_datas_fora_de_ordem(diario: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="ordem cronológica"):
        criar_atributos(diario.iloc[::-1])


@pytest.mark.parametrize("dias", [0, 1, 7, 8])
def test_bordas_do_calendario(diario: pd.DataFrame, dias: int) -> None:
    entrada = diario.iloc[:dias].copy()
    # Exercita também o parsing ISO8601 de um calendário vazio.
    entrada["data"] = entrada["data"].dt.strftime("%Y-%m-%d")
    resultado = criar_atributos(entrada)
    assert len(resultado) == dias
    assert resultado["previsao_possivel"].sum() == max(0, dias - 7)
    assert resultado["previsao_possivel"].dtype == bool
    if dias == 8:
        assert resultado.loc[7, "media_7d"] == 4.0


@pytest.mark.parametrize("inicio_alteracao", [10, 11])
def test_sem_vazamento(diario: pd.DataFrame, inicio_alteracao: int) -> None:
    original = criar_atributos(diario)
    alterado = diario.copy(deep=True)
    alterado.loc[inicio_alteracao:, "kwh"] = 99999.0
    resultado = criar_atributos(alterado)
    atributos = FEATURES + ["previsao_possivel"]
    pd.testing.assert_series_equal(original.loc[10, atributos], resultado.loc[10, atributos])


@pytest.mark.parametrize("coluna,valor", [("valido", False), ("kwh", float("nan"))])
def test_lacuna_de_consumo(diario: pd.DataFrame, coluna: str, valor: object) -> None:
    diario.loc[8, coluna] = valor
    resultado = criar_atributos(diario)
    assert resultado.loc[8, "previsao_possivel"]
    assert not resultado.loc[9:15, "previsao_possivel"].any()
    assert resultado.loc[9:15, "media_7d"].isna().all()
    assert pd.isna(resultado.loc[9, "lag_1"])
    assert pd.isna(resultado.loc[10, "lag_2"])
    assert pd.isna(resultado.loc[15, "lag_7"])
    assert resultado.loc[16:, "previsao_possivel"].all()
    assert len(resultado) == len(diario)


def test_normalizacao_em_memoria(diario: pd.DataFrame) -> None:
    diario["data"] = diario["data"].dt.strftime("%Y-%m-%d")
    diario["valido"] = "TrUe"
    diario.loc[8, "valido"] = "False"
    diario["kwh"] = diario["kwh"].astype(str)
    diario.loc[9, "kwh"] = ""
    resultado = criar_atributos(diario)
    assert not resultado.loc[8, "valido"]
    assert pd.isna(resultado.loc[9, "kwh"])
    assert pd.isna(resultado.loc[9, "lag_1"])
    assert resultado["kwh"].dtype == float


@pytest.mark.parametrize("valor", ["sim", "1", "", None, 1, 0])
def test_booleano_invalido(diario: pd.DataFrame, valor: object) -> None:
    diario["valido"] = diario["valido"].astype(object)
    diario.loc[0, "valido"] = valor
    with pytest.raises(ValueError, match="valido"):
        criar_atributos(diario)


@pytest.mark.parametrize("valor", ["sim", "1", ""])
def test_booleano_invalido_no_csv(tmp_path: Path, valor: str) -> None:
    caminho = tmp_path / "invalido.csv"
    caminho.write_text(f"data,kwh,valido\n2008-01-01,1,{valor}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="valido"):
        carregar_dados_diarios(caminho)


@pytest.mark.parametrize("coluna", ["data", "kwh", "valido"])
def test_coluna_obrigatoria(diario: pd.DataFrame, coluna: str) -> None:
    with pytest.raises(ValueError, match="Colunas obrigatórias"):
        criar_atributos(diario.drop(columns=coluna))


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("valor", ["data inválida", None, "2008-02-30"])
def test_data_invalida(diario: pd.DataFrame, valor: object) -> None:
    diario["data"] = diario["data"].astype(object)
    diario.loc[0, "data"] = valor
    with pytest.raises(ValueError, match="datas inválidas"):
        criar_atributos(diario)


def test_datas_duplicadas(diario: pd.DataFrame) -> None:
    diario.loc[1, "data"] = diario.loc[0, "data"]
    with pytest.raises(ValueError, match="duplicadas"):
        criar_atributos(diario)


def test_calendario_com_lacuna(diario: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="contínuo"):
        criar_atributos(diario.drop(index=5))


def test_intervalo_deve_ser_exatamente_um_dia(diario: pd.DataFrame) -> None:
    diario.loc[5, "data"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="exatamente 1 dia"):
        criar_atributos(diario)


@pytest.fixture
def diario_treinamento() -> pd.DataFrame:
    dias = 28
    return pd.DataFrame(
        {
            "data": pd.date_range("2008-12-20", periods=dias),
            "kwh": [10.0 + i % 5 + i * 0.3 for i in range(dias)],
            "valido": True,
        }
    )


def test_treinar_e_salvar(
    tmp_path: Path, diario_treinamento: pd.DataFrame, monkeypatch, capsys,
) -> None:
    caminho = tmp_path / "diario.csv"
    diario_treinamento.to_csv(caminho, index=False)
    destino = tmp_path / "models"
    atributos = criar_atributos(diario_treinamento)
    treino = atributos.loc[atributos["previsao_possivel"] & (atributos["data"] < "2009-01-01")]
    validacao = atributos.loc[atributos["data"] >= "2009-01-01"]
    assert validacao.iloc[0]["lag_1"] == diario_treinamento.loc[11, "kwh"]
    ajustes = []
    fit_original = Pipeline.fit

    def fit_monitorado(self, x, y, **kwargs):
        pd.testing.assert_frame_equal(x, treino[FEATURES])
        pd.testing.assert_series_equal(y, treino["kwh"])
        ajustes.append(self.named_steps["modelo"])
        return fit_original(self, x, y, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", fit_monitorado)
    alpha = treinar_e_salvar(caminho, destino)
    assert isinstance(alpha, float)
    assert alpha in ALPHAS_RIDGE
    assert {p.name for p in destino.iterdir()} == {"linear.joblib", "ridge.joblib"}
    assert len(ajustes) == 6
    assert isinstance(ajustes[0], LinearRegression)
    assert [m.alpha for m in ajustes[1:]] == ALPHAS_RIDGE

    scores = {}
    for nome, classe in (("linear", LinearRegression), ("ridge", Ridge)):
        pipeline = joblib.load(destino / f"{nome}.joblib")
        assert isinstance(pipeline, Pipeline)
        modelo = pipeline.named_steps["modelo"]
        assert isinstance(modelo, classe)
        assert modelo.fit_intercept
        prep = pipeline.named_steps["preprocessamento"]
        assert isinstance(prep, ColumnTransformer)
        assert prep.transformers_[0][2] == COLUNAS_CONSUMO
        assert prep.transformers_[1][2] == COLUNAS_CALENDARIO
        scaler = prep.named_transformers_["consumo"]
        assert isinstance(scaler, StandardScaler)
        assert scaler.n_samples_seen_ == len(treino)
        np.testing.assert_allclose(scaler.mean_, treino[COLUNAS_CONSUMO].mean())
        encoder = prep.named_transformers_["calendario"]
        assert isinstance(encoder, OneHotEncoder)
        assert encoder.handle_unknown == "ignore"
        assert encoder.sparse_output is False
        assert encoder.categories_[1].tolist() == [12]
        predicoes = pipeline.predict(validacao[FEATURES])
        assert len(predicoes) == len(validacao)
        assert np.isfinite(predicoes).all()
        if nome == "ridge":
            assert modelo.alpha == alpha
            assert modelo.solver == "cholesky"

    # Recalcula a seleção com os próprios candidatos já ajustados pelo treino.
    for modelo in ajustes[1:]:
        predicoes = modelo.predict(prep.transform(validacao[FEATURES]))
        scores[modelo.alpha] = float(np.sqrt(np.mean((predicoes - validacao["kwh"]) ** 2)))
    assert alpha == _selecionar_alpha(scores)
    saida = capsys.readouterr().out
    assert "treino=5, validação=16" in saida
    assert "Grade de alphas" in saida
    assert "Alpha escolhido" in saida
    assert "Tempo de execução" in saida
    assert saida.count("RMSE de validação=") == 6


@pytest.mark.parametrize("periodo", ["treino", "validação"])
def test_treinamento_sem_amostras(
    tmp_path: Path, diario_treinamento: pd.DataFrame, periodo: str,
) -> None:
    if periodo == "treino":
        diario_treinamento["data"] = pd.date_range("2009-01-01", periods=28)
    else:
        # Mantém datas da validação, mas torna seus alvos não avaliáveis.
        diario_treinamento.loc[diario_treinamento["data"] >= "2009-01-01", "valido"] = False
    caminho = tmp_path / "diario.csv"
    diario_treinamento.to_csv(caminho, index=False)
    destino = tmp_path / "models"
    with pytest.raises(ValueError, match=f"amostras avaliáveis.*{periodo}"):
        treinar_e_salvar(caminho, destino)
    assert not destino.exists()


def test_selecao_alpha_prioriza_rmse_e_desempata_pelo_menor() -> None:
    assert _selecionar_alpha({100: 2.0, 10: 1.0, 0.01: 3.0}) == 10.0
    assert _selecionar_alpha({100: 1.0, 10: 1.0, 0.01: 1.0}) == 0.01
