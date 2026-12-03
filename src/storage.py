from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import tempfile

import pandas as pd

from src.config import HISTORICO_CSV

COLUNAS_ENTRADA = [
    "data",
    "observado",
    "prev_linear",
    "prev_ridge",
    "prev_ingenuo",
    "erro",
]

COLUNAS_HISTORICO = [
    "id_execucao",
    "data",
    "alpha",
    "prev_linear",
    "prev_ridge",
    "prev_ingenuo",
    "observado",
    "erro",
]

COLUNAS_NUMERICAS = [
    "alpha",
    "prev_linear",
    "prev_ridge",
    "prev_ingenuo",
    "observado",
]


def _gerar_id_execucao() -> str:
    """Gera identificador UTC ISO 8601 com microssegundos para a execução."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def listar_execucoes(caminho_arquivo: str | Path = HISTORICO_CSV) -> pd.DataFrame:
    """Lê o histórico persistido em CSV ou retorna DataFrame vazio com o esquema oficial."""
    caminho = Path(caminho_arquivo)
    if not caminho.exists():
        return pd.DataFrame(columns=COLUNAS_HISTORICO)

    try:
        df = pd.read_csv(
            caminho,
            encoding="utf-8",
            dtype={"id_execucao": str, "data": str, "erro": str},
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise ValueError(
            f"Não foi possível ler o arquivo de histórico '{caminho}': {exc}"
        ) from exc

    colunas_encontradas = list(df.columns)
    if colunas_encontradas != COLUNAS_HISTORICO:
        raise ValueError(
            "Esquema inválido no arquivo de histórico. "
            f"Esperado: {COLUNAS_HISTORICO}; encontrado: {colunas_encontradas}."
        )

    for coluna in COLUNAS_NUMERICAS:
        try:
            df[coluna] = pd.to_numeric(df[coluna], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Valores inválidos na coluna numérica '{coluna}' do histórico '{caminho}': {exc}"
            ) from exc

    df["erro"] = df["erro"].fillna("")
    return df


def salvar_execucao(
    resultados: pd.DataFrame,
    alpha: float,
    caminho_arquivo: str | Path = HISTORICO_CSV,
) -> str:
    """Acrescenta os resultados de uma consulta ao histórico CSV e retorna o id_execucao."""
    if not isinstance(resultados, pd.DataFrame):
        raise ValueError("O parâmetro 'resultados' deve ser um DataFrame do pandas.")
    if resultados.empty:
        raise ValueError("Não é possível salvar uma execução sem linhas em 'resultados'.")

    colunas_faltantes = [c for c in COLUNAS_ENTRADA if c not in resultados.columns]
    if colunas_faltantes:
        raise ValueError(
            f"Colunas obrigatórias ausentes em 'resultados': {colunas_faltantes}."
        )

    if isinstance(alpha, bool):
        raise ValueError("O parâmetro 'alpha' deve ser um número finito.")
    try:
        alpha_float = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"O parâmetro 'alpha' deve ser numérico: {exc}") from exc
    if not math.isfinite(alpha_float):
        raise ValueError("O parâmetro 'alpha' deve ser um número finito.")

    novo = resultados[COLUNAS_ENTRADA].copy()
    id_execucao = _gerar_id_execucao()
    novo["id_execucao"] = id_execucao
    novo["alpha"] = alpha_float
    novo["erro"] = novo["erro"].fillna("").astype(str)
    novo = novo[COLUNAS_HISTORICO]

    caminho = Path(caminho_arquivo)
    if caminho.exists():
        existente = listar_execucoes(caminho)
        completo = (
            novo
            if existente.empty
            else pd.concat([existente, novo], ignore_index=True)
        )
    else:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        completo = novo

    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=caminho.parent,
            delete=False,
            mode="w",
            encoding="utf-8",
            newline="",
        ) as tmp:
            tmp_name = tmp.name
            completo.to_csv(tmp, index=False)
        os.replace(tmp_name, caminho)
    except OSError as exc:
        if tmp_name is not None:
            Path(tmp_name).unlink(missing_ok=True)
        raise OSError(
            f"Falha ao gravar o histórico em '{caminho}': {exc}"
        ) from exc

    return id_execucao
