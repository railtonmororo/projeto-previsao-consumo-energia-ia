import pandas as pd

from app import carregar_metricas


def test_carregar_metricas_usa_esquema_oficial(tmp_path) -> None:
    esperado = pd.DataFrame(
        [
            {
                "modelo": "linear",
                "mae": 4.08,
                "rmse": 5.39,
                "n_dias": 128,
            },
            {
                "modelo": "ridge",
                "mae": 4.06,
                "rmse": 5.31,
                "n_dias": 128,
            },
            {
                "modelo": "ingenuo",
                "mae": 5.46,
                "rmse": 7.26,
                "n_dias": 128,
            },
        ]
    )
    esperado.to_csv(tmp_path / "metricas.csv", index=False)

    metricas, erro = carregar_metricas(tmp_path)

    assert erro is None
    pd.testing.assert_frame_equal(metricas, esperado)


def test_carregar_metricas_rejeita_esquema_incompativel(tmp_path) -> None:
    pd.DataFrame(
        [{"modelo": "ridge", "n_amostras": 128, "mae_kwh": 4.06, "rmse_kwh": 5.31}]
    ).to_csv(tmp_path / "metricas.csv", index=False)

    metricas, erro = carregar_metricas(tmp_path)

    assert metricas is None
    assert erro is not None
    assert "modelo, mae, rmse, n_dias" in erro
