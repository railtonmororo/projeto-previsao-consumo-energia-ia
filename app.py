"""Interface web em Streamlit (P4) para previsão de consumo diário de energia elétrica (kWh)."""

from datetime import date, timedelta
from pathlib import Path

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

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
    VAL_END,
    VAL_START,
)
from src.data_prep import ler_dados_diarios

try:
    from src.prediction import prever_periodo
except ModuleNotFoundError as exc:
    if exc.name != "src.prediction":
        raise
    prever_periodo = None

try:
    from src.storage import listar_execucoes, salvar_execucao
except ModuleNotFoundError as exc:
    if exc.name != "src.storage":
        raise
    listar_execucoes = None
    salvar_execucao = None


# Paleta fixa definida em DESIGN.md ("Clareza Analítica")
COR_OBSERVADO = "#0f172a"
COR_RIDGE = "#2563eb"
COR_LINEAR = "#0d9488"
COR_INGENUO = "#d97706"
COR_GRADE = "#e2e8f0"
COR_TEXTO_SECUNDARIO = "#475569"

AVISO_METODOLOGICO = (
    "Cada previsão tem horizonte de um dia e utiliza os consumos reais observados "
    "nos dias anteriores. Um intervalo não representa uma previsão recursiva de vários dias."
)

DATA_TESTE_INICIO = date.fromisoformat(TEST_START)
DATA_TESTE_FIM = date.fromisoformat(TEST_END)


@st.cache_data
def carregar_serie_diaria(caminho_csv: Path = DATA_PROCESSED) -> pd.DataFrame:
    """Lê a série diária oficial preservando lacunas (NaN) nos dias inválidos."""
    df = ler_dados_diarios(caminho_csv).copy()
    df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce").where(df["valido"])
    return df


def carregar_alpha_ridge(pasta_modelos: Path = MODELS_DIR) -> float | None:
    """Obtém o hiperparâmetro alpha diretamente do pipeline Ridge já ajustado."""
    caminho_ridge = pasta_modelos / "ridge.joblib"
    if not caminho_ridge.exists():
        return None
    modelo_ridge = joblib.load(caminho_ridge)
    return float(modelo_ridge.named_steps["modelo"].alpha)


def carregar_metricas(
    pasta_resultados: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame | None, str | None]:
    """Lê as métricas experimentais geradas por src.prediction."""
    caminho = pasta_resultados / "metricas_teste.csv"
    if not caminho.exists():
        return None, (
            "Arquivo `results/metricas_teste.csv` ainda não encontrado. "
            "Execute `python -m src.prediction` (módulo P3) para gerar as métricas experimentais."
        )
    try:
        df = pd.read_csv(caminho)
    except Exception as exc:
        return None, f"Não foi possível ler `results/metricas_teste.csv`: {exc}"

    colunas_esperadas = {"modelo", "n_amostras", "mae_kwh", "rmse_kwh"}
    if not colunas_esperadas.issubset(df.columns):
        return None, (
            "Arquivo `results/metricas_teste.csv` está fora do esquema esperado "
            "(`modelo, n_amostras, mae_kwh, rmse_kwh`)."
        )
    return df, None


def formatar_alpha(alpha: float | None) -> str:
    if alpha is None:
        return "indisponível"
    return str(int(alpha)) if float(alpha).is_integer() else f"{alpha:g}"


def validar_intervalo_teste(data_inicio: date, data_fim: date) -> str | None:
    """Valida se o intervalo está contido no período oficial de teste."""
    if not isinstance(data_inicio, date) or not isinstance(data_fim, date):
        return "Preencha as duas datas. Nenhuma execução foi registrada."
    if not (
        DATA_TESTE_INICIO <= data_inicio <= DATA_TESTE_FIM
        and DATA_TESTE_INICIO <= data_fim <= DATA_TESTE_FIM
    ):
        return (
            f"O intervalo deve estar contido no período de teste "
            f"({DATA_TESTE_INICIO.strftime('%d/%m/%Y')} a {DATA_TESTE_FIM.strftime('%d/%m/%Y')}). "
            "Nenhuma execução foi registrada."
        )
    if data_inicio > data_fim:
        return (
            "A data inicial não pode ser posterior à data final. "
            "Nenhuma execução foi registrada."
        )
    return None


def obter_janela_anterior(
    df_diario: pd.DataFrame, data_inicio: date, dias: int = 7
) -> pd.DataFrame:
    """Retorna os 7 dias anteriores à data inicial, preservando lacunas (NaN)."""
    datas_janela = [
        (data_inicio - timedelta(days=offset)).isoformat()
        for offset in range(dias, 0, -1)
    ]
    base = pd.DataFrame({"data": datas_janela})
    combinado = base.merge(df_diario[["data", "kwh", "valido"]], on="data", how="left")
    combinado["status"] = combinado["valido"].map(
        lambda v: "Válido" if v is True else "Inválido (lacuna NaN)"
    )
    return combinado[["data", "kwh", "status"]]


def plotar_serie_historica(df_diario: pd.DataFrame) -> plt.Figure:
    """Plota o consumo diário real (2007–2009) em kWh sem conectar lacunas (NaN)."""
    datas = pd.to_datetime(df_diario["data"])
    consumo = df_diario["kwh"]

    fig, ax = plt.subplots(figsize=(12, 4.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.axvspan(
        pd.Timestamp(TRAIN_START),
        pd.Timestamp(TRAIN_END),
        color="#f1f5f9",
        alpha=0.55,
        label="Treino (2007–2008)",
    )
    ax.axvspan(
        pd.Timestamp(VAL_START),
        pd.Timestamp(VAL_END),
        color="#eff6ff",
        alpha=0.75,
        label="Validação (2009 S1)",
    )
    ax.axvspan(
        pd.Timestamp(TEST_START),
        pd.Timestamp(TEST_END),
        color="#fef3c7",
        alpha=0.65,
        label="Teste em destaque (2009 S2)",
    )
    ax.axvline(
        pd.Timestamp(TEST_START),
        color=COR_INGENUO,
        linestyle="--",
        linewidth=1.4,
    )

    # Matplotlib interrompe o traço automaticamente onde consumo é NaN
    ax.plot(
        datas,
        consumo,
        color=COR_OBSERVADO,
        linewidth=1.1,
        label="Consumo real (kWh)",
    )

    y_max = float(consumo.max()) if consumo.notna().any() else 70.0
    ax.set_ylim(0, y_max * 1.12)
    ax.text(
        pd.Timestamp("2007-02-01"),
        y_max * 1.04,
        "Treino (2007–2008)",
        fontsize=9,
        color=COR_TEXTO_SECUNDARIO,
        fontweight="bold",
    )
    ax.text(
        pd.Timestamp("2009-01-15"),
        y_max * 1.04,
        "Validação",
        fontsize=9,
        color="#1d4ed8",
        fontweight="bold",
    )
    ax.text(
        pd.Timestamp("2009-07-15"),
        y_max * 1.04,
        "Teste (2009 S2)",
        fontsize=9,
        color="#b45309",
        fontweight="bold",
    )

    ax.set_ylabel("Consumo diário (kWh)", color=COR_OBSERVADO, fontsize=10)
    ax.set_xlabel("Data", color=COR_TEXTO_SECUNDARIO, fontsize=9)
    ax.grid(axis="y", color=COR_GRADE, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="both", labelsize=9, colors=COR_TEXTO_SECUNDARIO)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout()
    return fig


def plotar_comparacao_previsao(df_res: pd.DataFrame, alpha_texto: str) -> plt.Figure:
    """Plota observado e as três previsões em kWh, preservando lacunas (NaN)."""
    datas = pd.to_datetime(df_res["data"])
    n_dias = len(df_res)
    marcador = "o" if n_dias <= 31 else None
    tamanho_marcador = 6 if n_dias == 1 else 4

    fig, ax = plt.subplots(figsize=(12, 4.0), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.plot(
        datas,
        pd.to_numeric(df_res["observado"], errors="coerce"),
        color=COR_OBSERVADO,
        linewidth=2.0,
        marker=marcador,
        markersize=tamanho_marcador,
        label="Observado",
    )
    ax.plot(
        datas,
        pd.to_numeric(df_res["prev_ridge"], errors="coerce"),
        color=COR_RIDGE,
        linewidth=1.8,
        marker=marcador,
        markersize=tamanho_marcador,
        label=f"Regressão Ridge (α = {alpha_texto})",
    )
    ax.plot(
        datas,
        pd.to_numeric(df_res["prev_linear"], errors="coerce"),
        color=COR_LINEAR,
        linewidth=1.6,
        marker=marcador,
        markersize=tamanho_marcador,
        label="Regressão Linear",
    )
    ax.plot(
        datas,
        pd.to_numeric(df_res["prev_ingenuo"], errors="coerce"),
        color=COR_INGENUO,
        linewidth=1.5,
        linestyle="--",
        marker=marcador,
        markersize=tamanho_marcador,
        label="Persistência (Baseline)",
    )

    ax.set_ylabel("Consumo diário (kWh)", color=COR_OBSERVADO, fontsize=10)
    ax.set_xlabel("Data", color=COR_TEXTO_SECUNDARIO, fontsize=9)
    ax.grid(axis="y", color=COR_GRADE, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    if n_dias <= 10:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    else:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=12))
    ax.tick_params(axis="both", labelsize=9, colors=COR_TEXTO_SECUNDARIO)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout()
    return fig


def resumir_consumo_mensal(df_diario: pd.DataFrame) -> pd.DataFrame:
    """Calcula médias diárias por mês sem transformar lacunas em consumo zero."""
    calendario = pd.date_range(TRAIN_START, TEST_END, freq="D", name="data")
    base = df_diario.assign(data=pd.to_datetime(df_diario["data"])).set_index("data")
    consumo = pd.to_numeric(base["kwh"], errors="coerce").where(base["valido"])
    consumo = consumo.reindex(calendario)
    mensal = consumo.resample("MS").agg(["mean", "count", "size"])
    return mensal.rename(
        columns={"mean": "media_kwh", "count": "dias_validos", "size": "dias_calendario"}
    ).reset_index()


def plotar_consumo_mensal(mensal: pd.DataFrame) -> plt.Figure:
    """Compara os meses de cada ano com escala comum e cobertura explícita."""
    meses = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
    fig, eixos = plt.subplots(1, 3, figsize=(12, 4.2), dpi=150, sharey=True)
    fig.patch.set_facecolor("#ffffff")
    maior_media = mensal["media_kwh"].max()
    limite = max(float(maior_media), 1.0) if pd.notna(maior_media) else 1.0
    for ax, ano in zip(eixos, range(2007, 2010)):
        dados = mensal.loc[mensal["data"].dt.year == ano]
        ax.set_facecolor("#ffffff")
        ax.bar(range(12), dados["media_kwh"], color=COR_OBSERVADO, width=0.65)
        for posicao, linha in enumerate(dados.itertuples(index=False)):
            disponivel = pd.notna(linha.media_kwh)
            ax.text(
                posicao,
                linha.media_kwh + limite * 0.025 if disponivel else limite * 0.025,
                f"{linha.dias_validos}/{linha.dias_calendario}",
                ha="center", fontsize=7, color=COR_TEXTO_SECUNDARIO,
            )
        ax.set_title(str(ano), loc="left", fontsize=11, color=COR_OBSERVADO)
        ax.set_xticks(range(12), meses, rotation=45, ha="right")
        ax.set_ylim(0, limite * 1.18)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=COR_GRADE, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#cbd5e1")
        ax.tick_params(axis="both", labelsize=8, colors=COR_TEXTO_SECUNDARIO)
    eixos[0].set_ylabel("Consumo médio diário (kWh)", fontsize=10, color=COR_OBSERVADO)
    fig.tight_layout(w_pad=2)
    return fig


def renderizar_aba_serie_historica(df_diario: pd.DataFrame) -> None:
    total_dias = len(df_diario)
    dias_validos = int(df_diario["valido"].sum())
    dias_invalidos = total_dias - dias_validos
    pct_validos = (dias_validos / total_dias * 100.0) if total_dias else 0.0
    media_kwh = float(df_diario["kwh"].mean()) if dias_validos else None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dias no calendário", f"{total_dias:,}".replace(",", "."))
    col2.metric(
        "Dias válidos",
        f"{dias_validos:,} ({pct_validos:.1f}%)".replace(",", "."),
    )
    col3.metric("Dias inválidos (lacunas)", f"{dias_invalidos}")
    col4.metric(
        "Consumo médio diário",
        f"{media_kwh:.2f} kWh".replace(".", ",") if media_kwh is not None else "Indisponível",
    )

    fig = plotar_serie_historica(df_diario)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "Lacunas correspondem a dias com menos de 1.440 medições válidas (`kwh = NaN`) "
        "e permanecem desconectadas no gráfico."
    )

    st.subheader("Consumo médio por mês")
    st.caption(
        "Média do consumo diário nos dias válidos de cada mês, em kWh. "
        "Os três anos usam a mesma escala para facilitar a comparação."
    )
    mensal = resumir_consumo_mensal(df_diario)
    fig_mensal = plotar_consumo_mensal(mensal)
    st.pyplot(fig_mensal, use_container_width=True)
    plt.close(fig_mensal)
    st.caption(
        "Acima das barras: dias válidos / dias no calendário. Dias inválidos não entram "
        "na média; meses sem dias válidos ficam sem barra. Trata-se da média diária, "
        "não do consumo total do mês."
    )


def renderizar_aba_previsao(
    df_diario: pd.DataFrame, alpha: float | None, alpha_texto: str
) -> None:
    st.info(AVISO_METODOLOGICO)
    if prever_periodo is None:
        st.warning("Previsões indisponíveis: o módulo de inferência ainda não foi integrado.")
    if alpha is None:
        st.warning("O modelo Ridge não está disponível. Integre os modelos ajustados para consultar.")

    with st.container(border=True):
        st.caption("Parâmetros relevantes do modelo carregado (somente leitura)")
        p1, p2, p3, p4 = st.columns(4)
        p1.markdown(f"**Regularização Ridge (α)**  \n`{alpha_texto}` (validação)")
        p2.markdown("**Horizonte**  \n1 dia (não recursivo)")
        p3.markdown("**Unidade**  \n`kWh`")
        p4.markdown(f"**Atributos ({len(FEATURES)})**  \n`{', '.join(FEATURES)}`")

    with st.form("form_previsao"):
        c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
        data_inicio = c1.date_input(
            "Data inicial (período de teste)",
            value=date(2009, 7, 1),
            min_value=DATA_TESTE_INICIO,
            max_value=DATA_TESTE_FIM,
            format="DD/MM/YYYY",
        )
        data_fim = c2.date_input(
            "Data final (período de teste)",
            value=date(2009, 7, 9),
            min_value=DATA_TESTE_INICIO,
            max_value=DATA_TESTE_FIM,
            format="DD/MM/YYYY",
        )
        enviado = c3.form_submit_button(
            "Executar", type="primary", use_container_width=True
        )

    if enviado:
        erro_validacao = validar_intervalo_teste(data_inicio, data_fim)
        if erro_validacao:
            st.error(erro_validacao)
        elif prever_periodo is None:
            st.warning(
                "O módulo de inferência `src/prediction.py` (P3) ainda não está disponível "
                "neste repositório. Assim que for integrado, as previsões serão executadas aqui."
            )
        elif alpha is None:
            st.error("Não foi possível obter o α do modelo Ridge. Nenhuma execução foi registrada.")
        else:
            inicio_iso = data_inicio.isoformat()
            fim_iso = data_fim.isoformat()
            try:
                resultados = prever_periodo(
                    inicio_iso,
                    fim_iso,
                    caminho_csv=DATA_PROCESSED,
                    pasta_modelos=MODELS_DIR,
                )
            except ValueError as exc:
                st.error(f"Entrada inválida: {exc}")
            except Exception as exc:
                st.error(f"Erro ao executar a previsão: {exc}")
            else:
                id_execucao = None
                erro_persistencia = None
                if salvar_execucao is None:
                    erro_persistencia = (
                        "Módulo `src/storage.py` (P5) ainda não está disponível; "
                        "a consulta foi exibida sem persistência em histórico."
                    )
                else:
                    try:
                        id_execucao = salvar_execucao(
                            resultados,
                            alpha,
                            caminho_arquivo=HISTORICO_CSV,
                        )
                    except Exception as exc:
                        erro_persistencia = (
                            f"Não foi possível gravar o histórico em `{HISTORICO_CSV}`: {exc}"
                        )

                janela_7d = obter_janela_anterior(df_diario, data_inicio, dias=7)
                st.session_state["ultima_consulta"] = {
                    "inicio": inicio_iso,
                    "fim": fim_iso,
                    "resultados": resultados,
                    "janela_7d": janela_7d,
                    "id_execucao": id_execucao,
                    "erro_persistencia": erro_persistencia,
                    "alpha_texto": alpha_texto,
                }

    consulta = st.session_state.get("ultima_consulta")
    if not consulta:
        return

    resultados: pd.DataFrame = consulta["resultados"]
    janela_7d: pd.DataFrame = consulta["janela_7d"]
    id_execucao: str | None = consulta["id_execucao"]
    erro_persistencia: str | None = consulta["erro_persistencia"]

    if erro_persistencia:
        st.warning(erro_persistencia)

    serie_erro = resultados["erro"].fillna("").astype(str).str.strip()
    n_recusas = int((serie_erro != "").sum())
    n_sem_observado = int(
        ((serie_erro == "") & resultados["observado"].isna()).sum()
    )
    prefixo_id = f"Execução `{id_execucao}` registrada: " if id_execucao else ""
    if n_recusas > 0 or n_sem_observado > 0:
        st.warning(
            f"{prefixo_id}{n_recusas} dia(s) recusado(s) por histórico insuficiente e "
            f"{n_sem_observado} dia(s) previsto(s) sem consumo observado."
        )
    elif id_execucao:
        st.success(
            f"Execução `{id_execucao}` concluída e salva no histórico "
            f"({len(resultados)} dia(s))."
        )

    st.subheader("Janela histórica anterior (7 dias antes da data inicial)")
    st.dataframe(
        janela_7d,
        use_container_width=True,
        hide_index=True,
        column_config={
            "data": st.column_config.TextColumn("Data"),
            "kwh": st.column_config.NumberColumn(
                "Consumo observado (kWh)", format="%.2f"
            ),
            "status": st.column_config.TextColumn("Status"),
        },
    )

    st.subheader("Gráfico comparativo (kWh)")
    fig_comp = plotar_comparacao_previsao(resultados, consulta["alpha_texto"])
    st.pyplot(fig_comp, use_container_width=True)
    plt.close(fig_comp)

    st.subheader("Tabela dos dias consultados")
    st.dataframe(
        resultados,
        use_container_width=True,
        hide_index=True,
        column_config={
            "data": st.column_config.TextColumn("Data"),
            "observado": st.column_config.NumberColumn(
                "Observado (kWh)", format="%.2f"
            ),
            "prev_linear": st.column_config.NumberColumn(
                "Linear (kWh)", format="%.2f"
            ),
            "prev_ridge": st.column_config.NumberColumn(
                "Ridge (kWh)", format="%.2f"
            ),
            "prev_ingenuo": st.column_config.NumberColumn(
                "Persistência (kWh)", format="%.2f"
            ),
            "erro": st.column_config.TextColumn("Erro / Observação"),
        },
    )

    csv_bytes = resultados.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Exportar CSV",
        data=csv_bytes,
        file_name=f"previsao_{consulta['inicio']}_{consulta['fim']}.csv",
        mime="text/csv",
    )
    st.caption(
        "Valores arredondados para 2 casas decimais apenas na exibição; "
        "o CSV exportado preserva a precisão interna completa."
    )


def renderizar_aba_historico() -> None:
    st.subheader("Métricas experimentais no teste")
    df_metricas, erro_metricas = carregar_metricas()
    if erro_metricas:
        st.info(erro_metricas)
    elif df_metricas is not None:
        st.dataframe(
            df_metricas,
            use_container_width=True,
            hide_index=True,
            column_config={
                "modelo": st.column_config.TextColumn("Modelo"),
                "mae_kwh": st.column_config.NumberColumn("MAE (kWh)", format="%.4f"),
                "rmse_kwh": st.column_config.NumberColumn("RMSE (kWh)", format="%.4f"),
                "n_amostras": st.column_config.NumberColumn(
                    "Dias avaliáveis (n_amostras)", format="%d"
                ),
            },
        )

    st.subheader("Gráficos da avaliação experimental (teste 2009 S2)")
    col_previsoes, col_residuos = st.columns(2)
    graficos_teste = (
        (
            col_previsoes,
            RESULTS_DIR / "grafico_previsoes_teste.png",
            "Previsões no conjunto de teste",
        ),
        (
            col_residuos,
            RESULTS_DIR / "grafico_residuos_teste.png",
            "Resíduos no conjunto de teste",
        ),
    )
    for coluna, caminho, legenda in graficos_teste:
        with coluna:
            if caminho.is_file():
                st.image(str(caminho), caption=legenda, width="stretch")
            else:
                st.info(
                    f"Gráfico `{caminho.name}` ainda não encontrado. "
                    "Execute `python -m src.prediction` para gerá-lo."
                )

    st.subheader("Histórico persistido de execuções")
    if listar_execucoes is None:
        st.warning(
            "O módulo de persistência `src/storage.py` (P5) ainda não está disponível "
            "neste repositório."
        )
        return

    try:
        df_hist = listar_execucoes(caminho_arquivo=HISTORICO_CSV)
    except Exception as exc:
        st.error(f"Não foi possível carregar o histórico de execuções: {exc}")
        return

    if df_hist.empty:
        st.info("Nenhuma execução registrada no histórico até o momento.")
    else:
        st.dataframe(
            df_hist,
            use_container_width=True,
            hide_index=True,
            column_config={
                "id_execucao": st.column_config.TextColumn("id_execucao"),
                "data": st.column_config.TextColumn("Data"),
                "alpha": st.column_config.NumberColumn("alpha", format="%.4g"),
                "prev_linear": st.column_config.NumberColumn(
                    "Linear (kWh)", format="%.2f"
                ),
                "prev_ridge": st.column_config.NumberColumn(
                    "Ridge (kWh)", format="%.2f"
                ),
                "prev_ingenuo": st.column_config.NumberColumn(
                    "Persistência (kWh)", format="%.2f"
                ),
                "observado": st.column_config.NumberColumn(
                    "Observado (kWh)", format="%.2f"
                ),
                "erro": st.column_config.TextColumn("Erro"),
            },
        )

    csv_hist = df_hist.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Exportar histórico CSV",
        data=csv_hist,
        file_name="historico_execucoes.csv",
        mime="text/csv",
        disabled=df_hist.empty,
    )


def main() -> None:
    st.set_page_config(
        page_title="Previsão de Consumo Diário de Energia (kWh)",
        layout="wide",
    )

    try:
        df_diario = carregar_serie_diaria()
    except Exception as exc:
        st.error(f"Erro ao carregar a série diária em `{DATA_PROCESSED}`: {exc}")
        return

    try:
        alpha = carregar_alpha_ridge()
    except Exception as exc:
        alpha = None
        st.warning(f"Não foi possível ler o modelo Ridge em `{MODELS_DIR}`: {exc}")

    alpha_texto = formatar_alpha(alpha)

    st.title("Previsão de Consumo Diário de Energia Elétrica")
    st.caption(
        f"Dataset UCI (2007–2009) · Unidade única: kWh · Horizonte: 1 dia · "
        f"Regressão Ridge (α = {alpha_texto})"
    )

    aba_serie, aba_previsao, aba_historico = st.tabs(
        ["Série histórica", "Previsão", "Histórico"]
    )
    with aba_serie:
        renderizar_aba_serie_historica(df_diario)
    with aba_previsao:
        renderizar_aba_previsao(df_diario, alpha, alpha_texto)
    with aba_historico:
        renderizar_aba_historico()


if __name__ == "__main__":
    main()
