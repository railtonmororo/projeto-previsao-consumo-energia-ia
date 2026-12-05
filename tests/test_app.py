import pandas as pd

from app import carregar_metricas


def test_carregar_metricas_usa_esquema_de_prediction(tmp_path) -> None:
    esperado = pd.DataFrame(
        [
            {
                "modelo": "ridge",
                "n_amostras": 128,
                "mae_kwh": 4.06,
                "rmse_kwh": 5.31,
            }
        ]
    )
    esperado.to_csv(tmp_path / "metricas_teste.csv", index=False)

    metricas, erro = carregar_metricas(tmp_path)

    assert erro is None
    pd.testing.assert_frame_equal(metricas, esperado)


def test_carregar_metricas_rejeita_esquema_legado(tmp_path) -> None:
    pd.DataFrame(
        [{"modelo": "ridge", "mae": 4.06, "rmse": 5.31, "n_dias": 128}]
    ).to_csv(tmp_path / "metricas_teste.csv", index=False)

    metricas, erro = carregar_metricas(tmp_path)

    assert metricas is None
    assert erro is not None
    assert "modelo, n_amostras, mae_kwh, rmse_kwh" in erro
