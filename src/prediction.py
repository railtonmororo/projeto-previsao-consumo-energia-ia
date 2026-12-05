"""Inferência e avaliação experimental dos modelos de previsão diária (P3)."""

from pathlib import Path
from typing import Any

import joblib
import matplotlib.dates as mdates
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import (
    DATA_PROCESSED,
    FEATURES,
    MODELS_DIR,
    RESULTS_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
)
from src.train import COLUNAS_CONSUMO, carregar_dados_diarios, criar_atributos

COLUNAS_PREVISAO = [
    "data",
    "observado",
    "prev_linear",
    "prev_ridge",
    "prev_ingenuo",
    "erro",
]

COLUNAS_PREVISOES_TESTE = [
    *COLUNAS_PREVISAO,
    "residuo_linear",
    "residuo_ridge",
    "residuo_ingenuo",
]

COLUNAS_METRICAS = ["modelo", "mae", "rmse", "n_dias"]

MODELOS_COMPARACAO = (
    ("linear", "prev_linear"),
    ("ridge", "prev_ridge"),
    ("ingenuo", "prev_ingenuo"),
)


def _normalizar_data_iso(valor: str | pd.Timestamp) -> pd.Timestamp:
    """Converte data ISO válida para Timestamp normalizado; rejeita formatos inválidos."""
    if valor is None or (isinstance(valor, str) and not valor.strip()):
        raise ValueError("A data deve ser informada no formato ISO (YYYY-MM-DD).")
    if isinstance(valor, str):
        try:
            data = pd.Timestamp(pd.to_datetime(valor.strip(), format="%Y-%m-%d", errors="raise"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Data inválida (esperado YYYY-MM-DD): {valor!r}.") from exc
    else:
        try:
            data = pd.Timestamp(valor)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Data inválida: {valor!r}.") from exc
    if pd.isna(data):
        raise ValueError(f"Data inválida: {valor!r}.")
    return data.normalize()


def _obter_pyplot() -> Any:
    """Importa matplotlib.pyplot sob demanda."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "A biblioteca 'matplotlib' é necessária para gerar gráficos."
        ) from exc
    return plt


def carregar_modelos(pasta_modelos: str | Path = MODELS_DIR) -> dict[str, Any]:
    """Carrega os pipelines ajustados linear.joblib e ridge.joblib."""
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


def extrair_limites_treino(
    df_atributos: pd.DataFrame,
    inicio_treino: str = TRAIN_START,
    fim_treino: str = TRAIN_END,
) -> dict[str, tuple[float, float]]:
    """Extrai mínimo e máximo observados nas amostras avaliáveis de treino."""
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


def prever_periodo(
    inicio: str | pd.Timestamp,
    fim: str | pd.Timestamp,
    caminho_csv: str | Path = DATA_PROCESSED,
    pasta_modelos: str | Path = MODELS_DIR,
) -> pd.DataFrame:
    """Prevê cada dia do intervalo de teste [inicio, fim] com horizonte de um dia."""
    data_inicio = _normalizar_data_iso(inicio)
    data_fim = _normalizar_data_iso(fim)
    if data_inicio > data_fim:
        raise ValueError("A data inicial não pode ser posterior à data final.")

    teste_inicio = pd.Timestamp(TEST_START)
    teste_fim = pd.Timestamp(TEST_END)
    if data_inicio < teste_inicio or data_fim > teste_fim:
        raise ValueError(
            f"O período solicitado deve estar contido no período de teste "
            f"({TEST_START} a {TEST_END})."
        )

    diario = carregar_dados_diarios(caminho_csv)
    atributos = criar_atributos(diario)
    if atributos.empty or data_inicio < atributos["data"].min() or data_fim > atributos["data"].max():
        raise ValueError(
            "O período solicitado deve estar dentro do calendário disponível nos dados."
        )

    periodo = atributos.loc[atributos["data"].between(data_inicio, data_fim)].copy()
    modelos = carregar_modelos(pasta_modelos)

    elegiveis = periodo.loc[periodo["previsao_possivel"]]
    previsoes_map: dict[pd.Timestamp, tuple[float, float, float]] = {}
    if not elegiveis.empty:
        x_entrada = elegiveis[FEATURES]
        if x_entrada.isna().any().any():
            raise ValueError("Existem valores ausentes em FEATURES após filtrar elegíveis.")
        preds_linear = modelos["linear"].predict(x_entrada).astype(float)
        preds_ridge = modelos["ridge"].predict(x_entrada).astype(float)
        preds_ingenuo = elegiveis["lag_1"].astype(float).to_numpy()
        for data_val, p_lin, p_rid, p_ing in zip(
            elegiveis["data"], preds_linear, preds_ridge, preds_ingenuo
        ):
            previsoes_map[data_val] = (float(p_lin), float(p_rid), float(p_ing))

    linhas: list[dict[str, Any]] = []
    for _, linha in periodo.iterrows():
        data_val = linha["data"]
        observado = (
            float(linha["kwh"])
            if bool(linha["valido"]) and pd.notna(linha["kwh"])
            else float("nan")
        )
        if data_val in previsoes_map:
            p_lin, p_rid, p_ing = previsoes_map[data_val]
            erro = ""
        else:
            p_lin = float("nan")
            p_rid = float("nan")
            p_ing = float("nan")
            erro = (
                f"Histórico insuficiente para prever {data_val.date()}: "
                "faltam 7 dias anteriores contínuos com medição válida."
            )
        linhas.append(
            {
                "data": data_val.strftime("%Y-%m-%d"),
                "observado": observado,
                "prev_linear": p_lin,
                "prev_ridge": p_rid,
                "prev_ingenuo": p_ing,
                "erro": erro,
            }
        )
    return pd.DataFrame(linhas, columns=COLUNAS_PREVISAO)


def calcular_metricas(df_previsoes: pd.DataFrame) -> pd.DataFrame:
    """Calcula MAE e RMSE comuns aos três métodos sobre os dias avaliáveis."""
    obrigatorias = {"observado", "prev_linear", "prev_ridge", "prev_ingenuo", "erro"}
    ausentes = obrigatorias.difference(df_previsoes.columns)
    if ausentes:
        raise ValueError(
            f"Colunas ausentes para cálculo de métricas: {', '.join(sorted(ausentes))}."
        )

    sem_erro = df_previsoes["erro"].fillna("").astype(str).str.strip().eq("")
    mascara_avaliavel = (
        sem_erro
        & df_previsoes["observado"].notna()
        & df_previsoes["prev_linear"].notna()
        & df_previsoes["prev_ridge"].notna()
        & df_previsoes["prev_ingenuo"].notna()
    )
    avaliaveis = df_previsoes.loc[mascara_avaliavel]
    n_dias = int(len(avaliaveis))

    linhas: list[dict[str, Any]] = []
    for nome_modelo, col_pred in MODELOS_COMPARACAO:
        if n_dias == 0:
            mae = float("nan")
            rmse = float("nan")
        else:
            y_true = avaliaveis["observado"].astype(float)
            y_pred = avaliaveis[col_pred].astype(float)
            mae = float(mean_absolute_error(y_true, y_pred))
            rmse = float(root_mean_squared_error(y_true, y_pred))
        linhas.append(
            {
                "modelo": nome_modelo,
                "mae": mae,
                "rmse": rmse,
                "n_dias": n_dias,
            }
        )
    return pd.DataFrame(linhas, columns=COLUNAS_METRICAS)


def analisar_extrapolacao_e_erros(
    df_atributos_completos: pd.DataFrame,
    df_previsoes: pd.DataFrame,
    top_n: int = 5,
) -> dict[str, Any]:
    """Analisa cobertura, limites de treino, vieses e maiores erros absolutos no teste."""
    limites = extrair_limites_treino(df_atributos_completos)
    merged = df_previsoes.copy()
    merged["data_dt"] = pd.to_datetime(merged["data"])
    teste_attrs = df_atributos_completos.loc[
        df_atributos_completos["data"].isin(merged["data_dt"]),
        ["data", *COLUNAS_CONSUMO],
    ]
    merged = merged.merge(teste_attrs, left_on="data_dt", right_on="data", how="left", suffixes=("", "_attr"))

    sem_erro = merged["erro"].fillna("").astype(str).str.strip().eq("")
    avaliavel_mask = (
        sem_erro
        & merged["observado"].notna()
        & merged["prev_linear"].notna()
        & merged["prev_ridge"].notna()
        & merged["prev_ingenuo"].notna()
    )
    avaliaveis = merged.loc[avaliavel_mask].copy()

    fora_faixa_features: dict[str, int] = {}
    for coluna in COLUNAS_CONSUMO:
        minimo, maximo = limites[coluna]
        fora = (avaliaveis[coluna] < minimo) | (avaliaveis[coluna] > maximo)
        fora_faixa_features[coluna] = int(fora.sum())

    min_kwh, max_kwh = limites["kwh"]
    fora_faixa_previsoes = {
        nome: int(((avaliaveis[col_pred] < min_kwh) | (avaliaveis[col_pred] > max_kwh)).sum())
        for nome, col_pred in MODELOS_COMPARACAO
    }

    resumo_residuos: dict[str, dict[str, float]] = {}
    for nome, col_pred in MODELOS_COMPARACAO:
        res = avaliaveis["observado"] - avaliaveis[col_pred]
        resumo_residuos[nome] = {
            "vies_medio_kwh": float(res.mean()) if not res.empty else float("nan"),
            "desvio_padrao_kwh": float(res.std(ddof=1)) if len(res) > 1 else float("nan"),
            "erro_abs_max_kwh": float(res.abs().max()) if not res.empty else float("nan"),
        }

    avaliaveis["erro_abs_ridge"] = (avaliaveis["observado"] - avaliaveis["prev_ridge"]).abs()
    maiores_erros_ridge = (
        avaliaveis.nlargest(top_n, "erro_abs_ridge")[
            ["data", "observado", "prev_linear", "prev_ridge", "prev_ingenuo", "erro_abs_ridge"]
        ]
        .reset_index(drop=True)
    )

    total_dias = int(len(df_previsoes))
    previsiveis = int(sem_erro.sum())
    n_avaliaveis = int(len(avaliaveis))

    return {
        "total_dias_teste": total_dias,
        "dias_previsiveis": previsiveis,
        "proporcao_previsiveis": previsiveis / total_dias if total_dias else 0.0,
        "dias_avaliaveis": n_avaliaveis,
        "proporcao_avaliaveis": n_avaliaveis / total_dias if total_dias else 0.0,
        "limites_treino": limites,
        "dias_fora_faixa_features": fora_faixa_features,
        "dias_fora_faixa_previsoes": fora_faixa_previsoes,
        "resumo_residuos": resumo_residuos,
        "maiores_erros_ridge": maiores_erros_ridge,
    }


def _selecionar_janela_comparacao(
    ordenado: pd.DataFrame, janela_dias: int, inicio_janela: str | pd.Timestamp | None
) -> tuple[pd.DataFrame, bool]:
    """Seleciona janela de dias corridos preservando NaNs; prioriza janela contínua."""
    if inicio_janela is not None:
        data_inicio = _normalizar_data_iso(inicio_janela).strftime("%Y-%m-%d")
        recorte = ordenado.loc[ordenado["data"] >= data_inicio].head(janela_dias).copy()
        if len(recorte) < 30:
            raise ValueError(
                f"A partir de {data_inicio} restam menos de 30 dias corridos."
            )
        avaliavel = (
            recorte["observado"].notna()
            & recorte["prev_linear"].notna()
            & recorte["prev_ridge"].notna()
            & recorte["prev_ingenuo"].notna()
        )
        return recorte, bool(avaliavel.all())

    avaliavel_serie = (
        ordenado["observado"].notna()
        & ordenado["prev_linear"].notna()
        & ordenado["prev_ridge"].notna()
        & ordenado["prev_ingenuo"].notna()
    )
    # Tenta encontrar a primeira janela contínua sem lacunas com pelo menos janela_dias
    for idx in range(0, len(ordenado) - janela_dias + 1):
        if avaliavel_serie.iloc[idx : idx + janela_dias].all():
            return ordenado.iloc[idx : idx + janela_dias].copy(), True

    # Não há janela contínua de >= janela_dias: escolhe janela de até 45 dias corridos
    # com maior número de dias avaliáveis, preservando todas as linhas (incluindo NaN).
    tamanho = min(len(ordenado), max(janela_dias, 45))
    melhor_idx = 0
    melhor_qtd = -1
    for idx in range(0, len(ordenado) - tamanho + 1):
        qtd = int(avaliavel_serie.iloc[idx : idx + tamanho].sum())
        if qtd > melhor_qtd:
            melhor_qtd = qtd
            melhor_idx = idx
    return ordenado.iloc[melhor_idx : melhor_idx + tamanho].copy(), False


def plotar_comparacao(
    df_previsoes: pd.DataFrame,
    janela_dias: int = 30,
    inicio_janela: str | pd.Timestamp | None = None,
    caminho_saida: str | Path | None = None,
) -> Any:
    """Plota observado e três previsões em >= 30 dias corridos preservando lacunas (NaN)."""
    if janela_dias < 30:
        raise ValueError("A janela de visualização deve ter ao menos 30 dias corridos.")
    if len(df_previsoes) < 30:
        raise ValueError("São necessários ao menos 30 dias corridos para o gráfico.")

    ordenado = df_previsoes.sort_values("data").reset_index(drop=True)
    recorte, eh_continua = _selecionar_janela_comparacao(ordenado, janela_dias, inicio_janela)
    datas = pd.to_datetime(recorte["data"])

    plt = _obter_pyplot()
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    ax.plot(datas, recorte["observado"], label="Observado (kWh)", color="#0f172a", linewidth=2.1)
    ax.plot(datas, recorte["prev_linear"], label="Linear", color="#0d9488", linestyle="--", linewidth=1.6)
    ax.plot(datas, recorte["prev_ridge"], label="Ridge", color="#2563eb", linestyle="-.", linewidth=1.8)
    ax.plot(
        datas,
        recorte["prev_ingenuo"],
        label="Persistência (lag_1)",
        color="#d97706",
        linestyle=":",
        linewidth=1.5,
    )

    n_lacunas = int(
        (
            recorte["observado"].isna()
            | recorte["prev_ridge"].isna()
        ).sum()
    )
    sufixo = (
        "janela contínua"
        if eh_continua and n_lacunas == 0
        else f"lacunas preservadas sem ligação: {n_lacunas} dia(s)"
    )
    ax.set_title(
        f"Consumo diário real vs. previsões ({len(recorte)} dias corridos — {sufixo})"
    )
    ax.set_xlabel("Data")
    ax.set_ylabel("Consumo (kWh)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()

    if caminho_saida is not None:
        destino = Path(caminho_saida)
        destino.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destino, dpi=150)
    return fig


def plotar_residuos(
    df_previsoes: pd.DataFrame,
    caminho_saida: str | Path | None = None,
) -> Any:
    """Plota resíduos ao longo do teste preservando lacunas (NaN) e dispersão real vs. previsto."""
    if df_previsoes.empty:
        raise ValueError("O DataFrame de previsões está vazio.")

    ordenado = df_previsoes.sort_values("data").reset_index(drop=True)
    datas = pd.to_datetime(ordenado["data"])

    plt = _obter_pyplot()
    fig, eixos = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
    ax_tempo, ax_disp = eixos

    for coluna_res, rotulo, cor in (
        ("residuo_linear", "Linear", "#0d9488"),
        ("residuo_ridge", "Ridge", "#2563eb"),
        ("residuo_ingenuo", "Persistência", "#d97706"),
    ):
        ax_tempo.plot(
            datas,
            ordenado[coluna_res],
            label=rotulo,
            color=cor,
            alpha=0.85,
            linewidth=1.2,
        )
    ax_tempo.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.0)
    ax_tempo.set_title("Resíduos ao longo do teste (lacunas preservadas)")
    ax_tempo.set_xlabel("Data")
    ax_tempo.set_ylabel("Resíduo (kWh)")
    ax_tempo.grid(True, alpha=0.3)
    ax_tempo.legend()
    ax_tempo.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    validos_disp = ordenado.dropna(subset=["observado", "prev_ridge", "prev_ingenuo"])
    if not validos_disp.empty:
        ax_disp.scatter(
            validos_disp["observado"],
            validos_disp["prev_ridge"],
            alpha=0.65,
            color="#2563eb",
            label="Ridge",
        )
        ax_disp.scatter(
            validos_disp["observado"],
            validos_disp["prev_ingenuo"],
            alpha=0.45,
            color="#d97706",
            label="Persistência",
        )
        limite_min = float(
            min(validos_disp["observado"].min(), validos_disp["prev_ridge"].min())
        )
        limite_max = float(
            max(validos_disp["observado"].max(), validos_disp["prev_ridge"].max())
        )
        ax_disp.plot(
            [limite_min, limite_max],
            [limite_min, limite_max],
            color="#0f172a",
            linestyle="--",
            label="Ideal (y = ŷ)",
        )
    ax_disp.set_title("Consumo Real vs. Previsto (dias avaliáveis)")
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


def avaliar_experimentos(
    caminho_csv: str | Path = DATA_PROCESSED,
    pasta_modelos: str | Path = MODELS_DIR,
    pasta_resultados: str | Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Avalia todo o período de teste e gera os quatro arquivos experimentais oficiais."""
    destino = Path(pasta_resultados)
    destino.mkdir(parents=True, exist_ok=True)

    previsoes_teste = prever_periodo(
        TEST_START,
        TEST_END,
        caminho_csv=caminho_csv,
        pasta_modelos=pasta_modelos,
    )
    previsoes_teste["residuo_linear"] = (
        previsoes_teste["observado"] - previsoes_teste["prev_linear"]
    )
    previsoes_teste["residuo_ridge"] = (
        previsoes_teste["observado"] - previsoes_teste["prev_ridge"]
    )
    previsoes_teste["residuo_ingenuo"] = (
        previsoes_teste["observado"] - previsoes_teste["prev_ingenuo"]
    )
    previsoes_teste = previsoes_teste[COLUNAS_PREVISOES_TESTE]

    metricas = calcular_metricas(previsoes_teste)
    metricas.to_csv(destino / "metricas.csv", index=False, encoding="utf-8")
    previsoes_teste.to_csv(destino / "previsoes_teste.csv", index=False, encoding="utf-8")

    plt = _obter_pyplot()
    fig_comp = plotar_comparacao(
        previsoes_teste,
        janela_dias=30,
        caminho_saida=destino / "comparacao.png",
    )
    fig_res = plotar_residuos(
        previsoes_teste,
        caminho_saida=destino / "residuos.png",
    )
    plt.close(fig_comp)
    plt.close(fig_res)

    atributos = criar_atributos(carregar_dados_diarios(caminho_csv))
    diagnostico = analisar_extrapolacao_e_erros(atributos, previsoes_teste)

    total = diagnostico["total_dias_teste"]
    prevs = diagnostico["dias_previsiveis"]
    avals = diagnostico["dias_avaliaveis"]
    print(f"=== Cobertura no teste ({TEST_START} a {TEST_END}) ===")
    print(
        f"Total: {total} dias | "
        f"Previsíveis: {prevs} ({diagnostico['proporcao_previsiveis'] * 100:.2f}%) | "
        f"Avaliáveis: {avals} ({diagnostico['proporcao_avaliaveis'] * 100:.2f}%)"
    )
    print("\n=== Métricas comparativas no teste (kWh) ===")
    print(metricas.to_string(index=False))
    print("\n=== Resumo de resíduos (kWh) ===")
    print(pd.DataFrame(diagnostico["resumo_residuos"]).T.to_string())
    print("\n=== Maiores erros absolutos (Ridge) ===")
    print(diagnostico["maiores_erros_ridge"].to_string(index=False))

    return metricas


if __name__ == "__main__":
    avaliar_experimentos()
