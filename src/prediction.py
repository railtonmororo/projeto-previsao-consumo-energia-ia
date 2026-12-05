from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import (
    DATA_PROCESSED,
    FEATURES,
    HISTORICO_CSV,
    MODELS_DIR,
    RESULTS_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
)
from src.train import COLUNAS_CONSUMO, carregar_dados_diarios, criar_atributos

METODOS_PREVISAO = {
    "linear": "pred_linear",
    "ridge": "pred_ridge",
    "persistencia": "pred_persistencia",
}

COLUNAS_HISTORICO = [
    "timestamp_registro",
    "data_alvo",
    "kwh_real",
    "pred_linear",
    "pred_ridge",
    "pred_persistencia",
    "lag_1",
    "lag_2",
    "lag_7",
    "media_7d",
    "alerta_extrapolacao",
]


def _normalizar_data_alvo(data_alvo: str | pd.Timestamp) -> pd.Timestamp:
    if data_alvo is None or (isinstance(data_alvo, str) and not data_alvo.strip()):
        raise ValueError("A data_alvo deve ser informada.")
    try:
        data = pd.Timestamp(data_alvo)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Data-alvo inválida: {data_alvo!r}.") from exc
    if pd.isna(data):
        raise ValueError(f"Data-alvo inválida: {data_alvo!r}.")
    return data.normalize()


def _obter_pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "A biblioteca 'matplotlib' é necessária para gerar gráficos. "
        ) from exc
    return plt


def carregar_modelos(pasta_modelos: str | Path = MODELS_DIR) -> dict[str, Any]:
    pasta = Path(pasta_modelos)
    modelos: dict[str, Any] = {}
    for nome in ("linear", "ridge"):
        caminho = pasta / f"{nome}.joblib"
        if not caminho.is_file():
            raise FileNotFoundError(
                f"Modelo '{nome}' não encontrado em: {caminho}. "
                "Execute 'python -m src.train' antes de prever."
            )
        modelos[nome] = joblib.load(caminho)
    return modelos


def validar_historico_suficiente(
    df_diario: pd.DataFrame, data_alvo: str | pd.Timestamp | None = None
) -> pd.DataFrame:
    atributos = criar_atributos(df_diario)
    if atributos.empty:
        raise ValueError("Histórico insuficiente: o conjunto de dados está vazio.")

    if data_alvo is None:
        if not atributos["previsao_possivel"].any():
            raise ValueError(
                "Histórico insuficiente: são necessários pelo menos 7 dias anteriores "
                "contínuos e válidos para calcular 'media_7d' e as defasagens."
            )
        return atributos

    alvo = _normalizar_data_alvo(data_alvo)
    mascara_alvo = atributos["data"] == alvo
    if not mascara_alvo.any():
        raise ValueError(
            f"A data-alvo {alvo.date()} não está presente no calendário preparado."
        )

    linha_alvo = atributos.loc[mascara_alvo].iloc[0]
    if not bool(linha_alvo["previsao_possivel"]):
        raise ValueError(
            f"Histórico insuficiente para prever {alvo.date()}: faltam 7 dias "
            "anteriores contínuos com medição válida."
        )
    return atributos


def extrair_limites_treino(
    df_atributos: pd.DataFrame,
    inicio_treino: str = TRAIN_START,
    fim_treino: str = TRAIN_END,
) -> dict[str, tuple[float, float]]:
    avaliaveis_treino = (
        df_atributos["previsao_possivel"]
        & df_atributos["valido"]
        & df_atributos["kwh"].notna()
        & df_atributos["data"].between(inicio_treino, fim_treino)
    )
    treino = df_atributos.loc[avaliaveis_treino]
    if treino.empty:
        raise ValueError("Não há amostras avaliáveis de treino para calcular limites.")

    limites: dict[str, tuple[float, float]] = {}
    for coluna in [*COLUNAS_CONSUMO, "kwh"]:
        limites[coluna] = (float(treino[coluna].min()), float(treino[coluna].max()))
    return limites


def _verificar_extrapolacao_linha(
    linha: pd.Series, limites_treino: dict[str, tuple[float, float]]
) -> list[str]:
    alertas: list[str] = []
    for coluna in COLUNAS_CONSUMO:
        minimo, maximo = limites_treino[coluna]
        valor = float(linha[coluna])
        if valor < minimo or valor > maximo:
            alertas.append(
                f"{coluna}={valor:.2f} fora de [{minimo:.2f}, {maximo:.2f}]"
            )
    return alertas


def prever_consumo(
    df_com_atributos: pd.DataFrame, modelos: dict[str, Any]
) -> pd.DataFrame:
    obrigatorias = {"data", "kwh", "valido", "previsao_possivel", *FEATURES}
    ausentes = obrigatorias.difference(df_com_atributos.columns)
    if ausentes:
        raise ValueError(
            f"Colunas ausentes para previsão: {', '.join(sorted(ausentes))}."
        )

    elegiveis = df_com_atributos.loc[df_com_atributos["previsao_possivel"]].copy()
    if elegiveis.empty:
        raise ValueError("Nenhuma linha possui histórico suficiente para previsão.")

    x_entrada = elegiveis[FEATURES]
    if x_entrada.isna().any().any():
        raise ValueError("Existem valores ausentes em FEATURES após filtrar elegíveis.")

    resultado = pd.DataFrame(
        {
            "data": elegiveis["data"],
            "kwh": elegiveis["kwh"].astype(float),
            "valido": elegiveis["valido"].astype(bool),
            "pred_linear": modelos["linear"].predict(x_entrada).astype(float),
            "pred_ridge": modelos["ridge"].predict(x_entrada).astype(float),
            "pred_persistencia": elegiveis["lag_1"].astype(float),
        },
        index=elegiveis.index,
    )
    for coluna in COLUNAS_CONSUMO:
        resultado[coluna] = elegiveis[coluna].astype(float)
    return resultado


def prever_proximo_dia(
    df_historico: pd.DataFrame,
    data_alvo: str | pd.Timestamp,
    pasta_modelos: str | Path = MODELS_DIR,
    limites_treino: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    alvo = _normalizar_data_alvo(data_alvo)
    base = df_historico.copy(deep=True)
    if "data" not in base.columns:
        raise ValueError("O DataFrame de histórico deve conter a coluna 'data'.")

    datas_parseadas = pd.to_datetime(base["data"], format="ISO8601", errors="coerce")
    if datas_parseadas.isna().any():
        raise ValueError("O histórico contém datas inválidas.")

    ultima_data = datas_parseadas.max().normalize()
    if alvo not in set(datas_parseadas.dt.normalize()):
        if alvo != ultima_data + pd.Timedelta(days=1):
            raise ValueError(
                f"Não é possível prever {alvo.date()}: o histórico termina em "
                f"{ultima_data.date()}, portanto falta o consumo do dia anterior (lag_1)."
            )
        linha_futura = pd.DataFrame(
            [{"data": alvo, "kwh": float("nan"), "valido": False}]
        )
        base = pd.concat([base, linha_futura], ignore_index=True)

    atributos = validar_historico_suficiente(base, data_alvo=alvo)
    modelos = carregar_modelos(pasta_modelos)

    linha_alvo_df = atributos.loc[atributos["data"] == alvo]
    previsoes = prever_consumo(linha_alvo_df, modelos).iloc[0]

    alertas_extrapolacao: list[str] = []
    if limites_treino is not None:
        alertas_extrapolacao = _verificar_extrapolacao_linha(
            linha_alvo_df.iloc[0], limites_treino
        )

    kwh_real = None if pd.isna(previsoes["kwh"]) else float(previsoes["kwh"])
    return {
        "data_alvo": alvo.strftime("%Y-%m-%d"),
        "kwh_real": kwh_real,
        "pred_linear": float(previsoes["pred_linear"]),
        "pred_ridge": float(previsoes["pred_ridge"]),
        "pred_persistencia": float(previsoes["pred_persistencia"]),
        "lag_1": float(previsoes["lag_1"]),
        "lag_2": float(previsoes["lag_2"]),
        "lag_7": float(previsoes["lag_7"]),
        "media_7d": float(previsoes["media_7d"]),
        "alerta_extrapolacao": "; ".join(alertas_extrapolacao),
    }


def prever_periodo(
    data_inicio: str | pd.Timestamp,
    data_fim: str | pd.Timestamp,
    caminho_csv: str | Path = DATA_PROCESSED,
    pasta_modelos: str | Path = MODELS_DIR,
) -> pd.DataFrame:
    """Prevê cada dia do intervalo com horizonte de um dia e histórico observado."""
    inicio = _normalizar_data_alvo(data_inicio)
    fim = _normalizar_data_alvo(data_fim)
    if inicio > fim:
        raise ValueError("A data inicial não pode ser posterior à data final.")

    diario = carregar_dados_diarios(caminho_csv)
    atributos = criar_atributos(diario)
    if atributos.empty or inicio < atributos["data"].min() or fim > atributos["data"].max():
        raise ValueError(
            "O período solicitado deve estar dentro do calendário disponível nos dados."
        )

    periodo = atributos.loc[atributos["data"].between(inicio, fim)].copy()
    modelos = carregar_modelos(pasta_modelos)
    elegiveis = periodo.loc[periodo["previsao_possivel"]]
    previsoes = (
        prever_consumo(elegiveis, modelos).set_index("data")
        if not elegiveis.empty
        else pd.DataFrame()
    )

    resultados: list[dict[str, Any]] = []
    for _, linha in periodo.iterrows():
        data = linha["data"]
        previsivel = bool(linha["previsao_possivel"])
        previsao = previsoes.loc[data] if previsivel else None
        observado = (
            float(linha["kwh"])
            if bool(linha["valido"]) and pd.notna(linha["kwh"])
            else float("nan")
        )
        resultados.append(
            {
                "data": data.strftime("%Y-%m-%d"),
                "observado": observado,
                "prev_linear": float(previsao["pred_linear"]) if previsivel else float("nan"),
                "prev_ridge": float(previsao["pred_ridge"]) if previsivel else float("nan"),
                "prev_ingenuo": (
                    float(previsao["pred_persistencia"]) if previsivel else float("nan")
                ),
                "erro": (
                    ""
                    if previsivel
                    else (
                        f"Histórico insuficiente para prever {data.date()}: faltam "
                        "7 dias anteriores contínuos com medição válida."
                    )
                ),
            }
        )
    return pd.DataFrame(
        resultados,
        columns=[
            "data",
            "observado",
            "prev_linear",
            "prev_ridge",
            "prev_ingenuo",
            "erro",
        ],
    )


def preparar_avaliacao_teste(
    caminho_csv: str | Path = DATA_PROCESSED,
    pasta_modelos: str | Path = MODELS_DIR,
    inicio_teste: str = TEST_START,
    fim_teste: str = TEST_END,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    diario = carregar_dados_diarios(caminho_csv)
    atributos = validar_historico_suficiente(diario)
    modelos = carregar_modelos(pasta_modelos)

    mascara_teste = (
        atributos["data"].between(inicio_teste, fim_teste)
        & atributos["previsao_possivel"]
        & atributos["valido"]
        & atributos["kwh"].notna()
    )
    teste_avaliavel = atributos.loc[mascara_teste]
    if teste_avaliavel.empty:
        raise ValueError(
            f"Nenhuma amostra avaliável encontrada no período {inicio_teste}..{fim_teste}."
        )

    avaliacao = prever_consumo(teste_avaliavel, modelos)
    for metodo, col_pred in METODOS_PREVISAO.items():
        avaliacao[f"residuo_{metodo}"] = avaliacao["kwh"] - avaliacao[col_pred]
    avaliacao["mes"] = avaliacao["data"].dt.month
    avaliacao["dia_semana"] = avaliacao["data"].dt.dayofweek
    return avaliacao.reset_index(drop=True), atributos


def calcular_metricas_comparativas(df_avaliacao: pd.DataFrame) -> pd.DataFrame:
    if df_avaliacao.empty:
        raise ValueError("O DataFrame de avaliação está vazio.")

    colunas_necessarias = {"kwh", *METODOS_PREVISAO.values()}
    ausentes = colunas_necessarias.difference(df_avaliacao.columns)
    if ausentes:
        raise ValueError(
            f"Colunas ausentes para métricas: {', '.join(sorted(ausentes))}."
        )

    if df_avaliacao[list(colunas_necessarias)].isna().any().any():
        raise ValueError(
            "Existem valores ausentes no conjunto de avaliação; "
            "os três métodos devem ser comparados sem NaNs."
        )

    y_true = df_avaliacao["kwh"]
    linhas = []
    for metodo, col_pred in METODOS_PREVISAO.items():
        y_pred = df_avaliacao[col_pred]
        linhas.append(
            {
                "modelo": metodo,
                "n_amostras": len(df_avaliacao),
                "mae_kwh": float(mean_absolute_error(y_true, y_pred)),
                "rmse_kwh": float(root_mean_squared_error(y_true, y_pred)),
            }
        )

    return pd.DataFrame(linhas).sort_values("rmse_kwh", ascending=True).reset_index(drop=True)


def analisar_extrapolacao_e_erros(
    df_atributos_completos: pd.DataFrame,
    df_avaliacao: pd.DataFrame,
    top_n: int = 5,
) -> dict[str, Any]:
    limites = extrair_limites_treino(df_atributos_completos)

    fora_faixa_features: dict[str, int] = {}
    for coluna in COLUNAS_CONSUMO:
        minimo, maximo = limites[coluna]
        fora = (df_avaliacao[coluna] < minimo) | (df_avaliacao[coluna] > maximo)
        fora_faixa_features[coluna] = int(fora.sum())

    min_kwh, max_kwh = limites["kwh"]
    fora_faixa_previsoes = {
        metodo: int(
            ((df_avaliacao[col_pred] < min_kwh) | (df_avaliacao[col_pred] > max_kwh)).sum()
        )
        for metodo, col_pred in METODOS_PREVISAO.items()
    }

    resumo_residuos: dict[str, dict[str, float]] = {}
    for metodo in METODOS_PREVISAO:
        res = df_avaliacao[f"residuo_{metodo}"]
        resumo_residuos[metodo] = {
            "vies_medio_kwh": float(res.mean()),
            "desvio_padrao_kwh": float(res.std(ddof=1)),
            "erro_abs_max_kwh": float(res.abs().max()),
        }

    erros_mensais = (
        df_avaliacao.assign(abs_err_ridge=df_avaliacao["residuo_ridge"].abs())
        .groupby("mes", as_index=False)
        .agg(
            n_dias=("data", "count"),
            mae_ridge=("abs_err_ridge", "mean"),
            vies_ridge=("residuo_ridge", "mean"),
            kwh_medio=("kwh", "mean"),
        )
    )

    maiores_erros_ridge = (
        df_avaliacao.assign(erro_abs_ridge=df_avaliacao["residuo_ridge"].abs())
        .nlargest(top_n, "erro_abs_ridge")[
            ["data", "kwh", "pred_linear", "pred_ridge", "pred_persistencia", "erro_abs_ridge"]
        ]
        .copy()
    )

    return {
        "limites_treino": limites,
        "dias_fora_faixa_features": fora_faixa_features,
        "dias_fora_faixa_previsoes": fora_faixa_previsoes,
        "resumo_residuos": resumo_residuos,
        "erros_mensais_ridge": erros_mensais,
        "maiores_erros_ridge": maiores_erros_ridge,
    }


def plotar_previsoes(
    df_avaliacao: pd.DataFrame,
    janela_dias: int = 30,
    inicio_janela: str | pd.Timestamp | None = None,
    caminho_saida: str | Path | None = None,
) -> Any:
    if janela_dias < 30:
        raise ValueError("A janela de visualização deve ter ao menos 30 dias.")
    if len(df_avaliacao) < 30:
        raise ValueError("São necessários ao menos 30 dias avaliados para o gráfico.")

    ordenado = df_avaliacao.sort_values("data").reset_index(drop=True)
    if inicio_janela is not None:
        data_inicio = _normalizar_data_alvo(inicio_janela)
        recorte = ordenado.loc[ordenado["data"] >= data_inicio].head(janela_dias)
        if len(recorte) < 30:
            raise ValueError(
                f"A partir de {data_inicio.date()} restam menos de 30 dias avaliáveis."
            )
    else:
        recorte = ordenado.head(janela_dias)

    plt = _obter_pyplot()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(recorte["data"], recorte["kwh"], label="Real (kWh)", color="black", linewidth=2.2)
    ax.plot(recorte["data"], recorte["pred_linear"], label="Linear", linestyle="--", linewidth=1.6)
    ax.plot(recorte["data"], recorte["pred_ridge"], label="Ridge", linestyle="-.", linewidth=1.8)
    ax.plot(
        recorte["data"],
        recorte["pred_persistencia"],
        label="Persistência (lag_1)",
        linestyle=":",
        linewidth=1.5,
    )
    ax.set_title(
        f"Consumo diário real vs. previsões ({len(recorte)} dias avaliados)"
    )
    ax.set_xlabel("Data")
    ax.set_ylabel("Consumo (kWh)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()

    if caminho_saida is not None:
        destino = Path(caminho_saida)
        destino.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino, dpi=150)
    return fig


def plotar_residuos(
    df_avaliacao: pd.DataFrame,
    caminho_saida: str | Path | None = None,
) -> Any:
    if df_avaliacao.empty:
        raise ValueError("O DataFrame de avaliação está vazio.")

    plt = _obter_pyplot()
    fig, eixos = plt.subplots(1, 2, figsize=(14, 5))

    ax_tempo, ax_disp = eixos
    for metodo, rotulo in (
        ("linear", "Linear"),
        ("ridge", "Ridge"),
        ("persistencia", "Persistência"),
    ):
        ax_tempo.plot(
            df_avaliacao["data"],
            df_avaliacao[f"residuo_{metodo}"],
            label=rotulo,
            alpha=0.85,
            linewidth=1.2,
        )
    ax_tempo.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax_tempo.set_title("Resíduos ao longo do teste (Real - Previsto)")
    ax_tempo.set_xlabel("Data")
    ax_tempo.set_ylabel("Resíduo (kWh)")
    ax_tempo.grid(True, alpha=0.3)
    ax_tempo.legend()

    ax_disp.scatter(
        df_avaliacao["kwh"],
        df_avaliacao["pred_ridge"],
        alpha=0.65,
        label="Ridge",
    )
    ax_disp.scatter(
        df_avaliacao["kwh"],
        df_avaliacao["pred_persistencia"],
        alpha=0.45,
        label="Persistência",
    )
    limite_min = float(
        min(df_avaliacao["kwh"].min(), df_avaliacao["pred_ridge"].min())
    )
    limite_max = float(
        max(df_avaliacao["kwh"].max(), df_avaliacao["pred_ridge"].max())
    )
    ax_disp.plot(
        [limite_min, limite_max],
        [limite_min, limite_max],
        color="black",
        linestyle="--",
        label="Ideal (y = ŷ)",
    )
    ax_disp.set_title("Consumo Real vs. Previsto (Teste jul–dez/2009)")
    ax_disp.set_xlabel("Consumo Real (kWh)")
    ax_disp.set_ylabel("Consumo Previsto (kWh)")
    ax_disp.grid(True, alpha=0.3)
    ax_disp.legend()

    fig.autofmt_xdate()
    fig.tight_layout()

    if caminho_saida is not None:
        destino = Path(caminho_saida)
        destino.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino, dpi=150)
    return fig


def registrar_historico_previsao(
    registro: dict[str, Any], caminho_historico: str | Path = HISTORICO_CSV
) -> Path:
    destino = Path(caminho_historico)
    destino.parent.mkdir(parents=True, exist_ok=True)

    linha = {
        "timestamp_registro": pd.Timestamp.now().isoformat(timespec="seconds"),
        "data_alvo": registro["data_alvo"],
        "kwh_real": registro.get("kwh_real"),
        "pred_linear": registro["pred_linear"],
        "pred_ridge": registro["pred_ridge"],
        "pred_persistencia": registro["pred_persistencia"],
        "lag_1": registro["lag_1"],
        "lag_2": registro["lag_2"],
        "lag_7": registro["lag_7"],
        "media_7d": registro["media_7d"],
        "alerta_extrapolacao": registro.get("alerta_extrapolacao", ""),
    }
    df_novo = pd.DataFrame([linha], columns=COLUNAS_HISTORICO)
    arquivo_com_conteudo = destino.exists() and destino.stat().st_size > 0
    df_novo.to_csv(
        destino,
        mode="a" if arquivo_com_conteudo else "w",
        header=not arquivo_com_conteudo,
        index=False,
    )
    return destino


def carregar_historico_previsoes(
    caminho_historico: str | Path = HISTORICO_CSV,
) -> pd.DataFrame:
    caminho = Path(caminho_historico)
    if not caminho.is_file() or caminho.stat().st_size == 0:
        return pd.DataFrame(columns=COLUNAS_HISTORICO)
    return pd.read_csv(caminho)


def executar_experimento_p3(
    caminho_csv: str | Path = DATA_PROCESSED,
    pasta_modelos: str | Path = MODELS_DIR,
    pasta_resultados: str | Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    destino = Path(pasta_resultados)
    destino.mkdir(parents=True, exist_ok=True)

    df_avaliacao, df_atributos = preparar_avaliacao_teste(
        caminho_csv=caminho_csv, pasta_modelos=pasta_modelos
    )
    metricas = calcular_metricas_comparativas(df_avaliacao)
    diagnostico = analisar_extrapolacao_e_erros(df_atributos, df_avaliacao)

    metricas.to_csv(destino / "metricas_teste.csv", index=False)
    df_avaliacao.to_csv(destino / "previsoes_teste.csv", index=False)

    plt = _obter_pyplot()
    fig_prev = plotar_previsoes(
        df_avaliacao,
        janela_dias=45,
        caminho_saida=destino / "grafico_previsoes_teste.png",
    )
    fig_res = plotar_residuos(
        df_avaliacao,
        caminho_saida=destino / "grafico_residuos_teste.png",
    )
    plt.close(fig_prev)
    plt.close(fig_res)

    print("=== Comparação no conjunto de teste (jul–dez/2009) ===")
    print(metricas.to_string(index=False))
    print("\n=== Resumo de resíduos (kWh) ===")
    print(pd.DataFrame(diagnostico["resumo_residuos"]).T.to_string())
    print("\n=== Dias fora da faixa do treino (features) ===")
    print(diagnostico["dias_fora_faixa_features"])

    return df_avaliacao, metricas, diagnostico


if __name__ == "__main__":
    executar_experimento_p3()


    
    