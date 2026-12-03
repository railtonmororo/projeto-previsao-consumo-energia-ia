import re
import time

import pandas as pd
import pytest

from src.storage import COLUNAS_HISTORICO, listar_execucoes, salvar_execucao


def _criar_resultado_exemplo() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "data": "2009-07-10",
                "observado": 21.5,
                "prev_linear": 20.8,
                "prev_ridge": 21.1,
                "prev_ingenuo": 22.0,
                "erro": "",
            },
            {
                "data": "2009-07-11",
                "observado": 19.3,
                "prev_linear": 19.9,
                "prev_ridge": 19.7,
                "prev_ingenuo": 21.5,
                "erro": "",
            },
        ]
    )


def test_listar_execucoes_arquivo_inexistente_retorna_vazio_com_esquema(tmp_path):
    arquivo = tmp_path / "historico.csv"
    df = listar_execucoes(arquivo)

    assert df.empty
    assert list(df.columns) == COLUNAS_HISTORICO


def test_salvar_reabrir_e_acrescentar_sem_perder_anteriores(tmp_path):
    arquivo = tmp_path / "subdir" / "historico.csv"
    primeira = _criar_resultado_exemplo()
    segunda = pd.DataFrame(
        [
            {
                "data": "2009-08-01",
                "observado": 18.0,
                "prev_linear": 18.4,
                "prev_ridge": 18.2,
                "prev_ingenuo": 17.9,
                "erro": "",
            }
        ]
    )

    id_1 = salvar_execucao(primeira, alpha=10.0, caminho_arquivo=arquivo)
    time.sleep(0.02)
    id_2 = salvar_execucao(segunda, alpha=10.0, caminho_arquivo=arquivo)

    padrao_utc_iso = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
    assert padrao_utc_iso.match(id_1)
    assert padrao_utc_iso.match(id_2)
    assert id_1 != id_2

    historico = listar_execucoes(arquivo)
    assert list(historico.columns) == COLUNAS_HISTORICO
    assert len(historico) == 3
    assert list(historico["id_execucao"]) == [id_1, id_1, id_2]
    assert list(historico["data"]) == ["2009-07-10", "2009-07-11", "2009-08-01"]
    assert list(historico["alpha"]) == [10.0, 10.0, 10.0]
    assert pytest.approx(historico.loc[0, "prev_ridge"]) == 21.1
    assert pytest.approx(historico.loc[2, "observado"]) == 18.0


def test_salvar_nao_modifica_dataframe_original(tmp_path):
    arquivo = tmp_path / "historico.csv"
    resultados = _criar_resultado_exemplo()
    copia_original = resultados.copy(deep=True)

    salvar_execucao(resultados, alpha=1.0, caminho_arquivo=arquivo)

    pd.testing.assert_frame_equal(resultados, copia_original)


def test_salvar_preserva_recusa_e_dia_sem_observado(tmp_path):
    arquivo = tmp_path / "historico.csv"
    resultados = pd.DataFrame(
        [
            {
                "data": "2009-07-15",
                "observado": float("nan"),
                "prev_linear": 20.1,
                "prev_ridge": 20.2,
                "prev_ingenuo": 19.8,
                "erro": "",
            },
            {
                "data": "2009-07-16",
                "observado": 12.5,
                "prev_linear": float("nan"),
                "prev_ridge": float("nan"),
                "prev_ingenuo": float("nan"),
                "erro": "Histórico insuficiente",
            },
        ]
    )

    salvar_execucao(resultados, alpha=10.0, caminho_arquivo=arquivo)
    historico = listar_execucoes(arquivo)

    assert len(historico) == 2
    assert pd.isna(historico.loc[0, "observado"])
    assert pytest.approx(historico.loc[0, "prev_ridge"]) == 20.2
    assert historico.loc[0, "erro"] == ""

    assert pytest.approx(historico.loc[1, "observado"]) == 12.5
    assert pd.isna(historico.loc[1, "prev_linear"])
    assert pd.isna(historico.loc[1, "prev_ridge"])
    assert pd.isna(historico.loc[1, "prev_ingenuo"])
    assert historico.loc[1, "erro"] == "Histórico insuficiente"


def test_arquivo_invalido_gera_erro_sem_apagar_dados(tmp_path):
    arquivo = tmp_path / "historico.csv"
    conteudo_invalido = "col_errada_1,col_errada_2\n1,2\n"
    arquivo.write_text(conteudo_invalido, encoding="utf-8")

    with pytest.raises(ValueError):
        listar_execucoes(arquivo)

    with pytest.raises(ValueError):
        salvar_execucao(_criar_resultado_exemplo(), alpha=10.0, caminho_arquivo=arquivo)

    assert arquivo.read_text(encoding="utf-8") == conteudo_invalido


def test_salvar_valida_entradas_invalidas(tmp_path):
    arquivo = tmp_path / "historico.csv"

    df_vazio = _criar_resultado_exemplo().iloc[0:0]
    with pytest.raises(ValueError):
        salvar_execucao(df_vazio, alpha=10.0, caminho_arquivo=arquivo)

    df_sem_coluna = _criar_resultado_exemplo().drop(columns=["prev_ridge"])
    with pytest.raises(ValueError):
        salvar_execucao(df_sem_coluna, alpha=10.0, caminho_arquivo=arquivo)

    with pytest.raises(ValueError):
        salvar_execucao(_criar_resultado_exemplo(), alpha=float("nan"), caminho_arquivo=arquivo)

    assert not arquivo.exists()
