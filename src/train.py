"""Atributos causais, treinamento e seleção de Ridge na validação da P2."""

from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
from pandas.api.types import is_bool, is_datetime64_any_dtype
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    DATA_PROCESSED, FEATURES, MODELS_DIR, TRAIN_START, TRAIN_END, VAL_START, VAL_END,
)

COLUNAS_CONSUMO = ["lag_1", "lag_2", "lag_7", "media_7d"]
COLUNAS_CALENDARIO = ["dia_semana", "mes"]
ALPHAS_RIDGE = [0.01, 0.1, 1, 10, 100]


def _interpretar_booleano(valor: object) -> bool:
    """Aceita somente booleanos reais ou suas representações textuais."""
    if is_bool(valor):
        return bool(valor)
    if isinstance(valor, str):
        texto = valor.strip().lower()
        if texto == "true":
            return True
        if texto == "false":
            return False
    raise ValueError(f"Valor inválido na coluna 'valido': {valor!r}.")


def _normalizar_dados(df_diario: pd.DataFrame) -> pd.DataFrame:
    """Copia os dados e valida os tipos das colunas obrigatórias."""
    obrigatorias = {"data", "kwh", "valido"}
    ausentes = obrigatorias.difference(df_diario.columns)
    if ausentes:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(sorted(ausentes))}.")

    diario = df_diario.copy(deep=True)
    if not is_datetime64_any_dtype(diario["data"]):
        diario["data"] = pd.to_datetime(
            diario["data"], format="ISO8601", errors="coerce"
        )
    if diario["data"].isna().any():
        raise ValueError("A coluna 'data' contém datas inválidas ou ausentes (NaT).")
    diario["valido"] = diario["valido"].map(_interpretar_booleano).astype(bool)
    consumo = diario["kwh"].replace(r"^\s*$", float("nan"), regex=True)
    diario["kwh"] = pd.to_numeric(consumo, errors="raise").astype(float)
    return diario


def carregar_dados_diarios(caminho_csv: str | Path = DATA_PROCESSED) -> pd.DataFrame:
    """Lê o CSV sem converter strings como 'False' em verdadeiro."""
    # Preserva o texto de valido para rejeitar também valores vazios ou numéricos.
    diario = pd.read_csv(caminho_csv, dtype={"valido": "str"})
    return _normalizar_dados(diario)


def criar_atributos(df_diario: pd.DataFrame) -> pd.DataFrame:
    """Preserva o calendário e usa somente consumos anteriores à data-alvo.

    Deve ser aplicada ao calendário completo antes das divisões temporais.
    A disponibilidade da previsão independe da presença do próprio alvo.
    """
    diario = _normalizar_dados(df_diario)
    if diario["data"].duplicated().any():
        raise ValueError("A coluna 'data' contém datas duplicadas.")
    if not diario["data"].is_monotonic_increasing:
        raise ValueError("As datas devem estar em ordem cronológica crescente.")
    intervalos = diario["data"].diff().iloc[1:]
    if not intervalos.eq(pd.Timedelta(days=1)).all():
        raise ValueError("O calendário deve ser contínuo, com intervalos de exatamente 1 dia.")

    kwh_valido = diario["kwh"].where(diario["valido"])
    for atraso in (1, 2, 7):
        diario[f"lag_{atraso}"] = kwh_valido.shift(atraso)
    diario["media_7d"] = kwh_valido.shift(1).rolling(7, min_periods=7).mean()
    diario["dia_semana"] = diario["data"].dt.day_of_week
    diario["mes"] = diario["data"].dt.month
    diario["previsao_possivel"] = diario["media_7d"].notna()
    return diario


def _criar_pipeline(modelo: LinearRegression | Ridge) -> Pipeline:
    """Cria um pré-processador independente para cada ajuste no treino."""
    preprocessamento = ColumnTransformer(
        [
            ("consumo", StandardScaler(), COLUNAS_CONSUMO),
            ("calendario", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             COLUNAS_CALENDARIO),
        ]
    )
    return Pipeline([("preprocessamento", preprocessamento), ("modelo", modelo)])


def _selecionar_alpha(rmse_por_alpha: dict[float, float]) -> float:
    """Em RMSEs iguais, prefere o menor alpha, independentemente da ordem."""
    return float(min(rmse_por_alpha, key=lambda alpha: (rmse_por_alpha[alpha], alpha)))


def treinar_e_salvar(
    caminho_csv: str | Path = DATA_PROCESSED,
    pasta_modelos: str | Path = MODELS_DIR,
) -> float:
    """Seleciona Ridge na validação e persiste pipelines ajustados só no treino.

    Os atributos são calculados antes dos recortes para preservar o histórico
    na fronteira treino/validação. O período reservado à P3 não é avaliado.
    """
    inicio = perf_counter()
    diario = criar_atributos(carregar_dados_diarios(caminho_csv))
    avaliaveis = diario["previsao_possivel"] & diario["valido"] & diario["kwh"].notna()
    treino = diario.loc[avaliaveis & diario["data"].between(TRAIN_START, TRAIN_END)]
    validacao = diario.loc[avaliaveis & diario["data"].between(VAL_START, VAL_END)]
    for nome, recorte in (("treino", treino), ("validação", validacao)):
        if recorte.empty:
            raise ValueError(f"Não há amostras avaliáveis no período de {nome}.")

    x_treino, y_treino = treino[FEATURES], treino["kwh"]
    x_validacao, y_validacao = validacao[FEATURES], validacao["kwh"]
    print(f"Amostras avaliáveis: treino={len(treino)}, validação={len(validacao)}")
    print(f"Grade de alphas Ridge: {ALPHAS_RIDGE}")
    linear = _criar_pipeline(LinearRegression(fit_intercept=True))
    linear.fit(x_treino, y_treino)
    rmse_linear = root_mean_squared_error(y_validacao, linear.predict(x_validacao))
    print(f"Linear: RMSE de validação={rmse_linear:.6f}")

    candidatos = {}
    rmse_por_alpha = {}
    for alpha in ALPHAS_RIDGE:
        pipeline = _criar_pipeline(Ridge(alpha=alpha, solver="cholesky", fit_intercept=True))
        pipeline.fit(x_treino, y_treino)
        rmse = root_mean_squared_error(y_validacao, pipeline.predict(x_validacao))
        candidatos[alpha] = pipeline
        rmse_por_alpha[alpha] = float(rmse)
        print(f"Ridge alpha={alpha}: RMSE de validação={rmse:.6f}")
    melhor_alpha = _selecionar_alpha(rmse_por_alpha)
    print(f"Alpha escolhido: {melhor_alpha}")

    destino = Path(pasta_modelos)
    destino.mkdir(parents=True, exist_ok=True)
    for nome, pipeline in (("linear", linear), ("ridge", candidatos[melhor_alpha])):
        caminho = destino / f"{nome}.joblib"
        joblib.dump(pipeline, caminho)
        print(f"Modelo salvo: {caminho}")
    print(f"Tempo de execução em CPU (perf_counter): {perf_counter() - inicio:.3f} s")
    return melhor_alpha


if __name__ == "__main__":
    treinar_e_salvar()
