from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data/raw/individual+household+electric+power+consumption.zip"
DATA_PROCESSED = ROOT / "data/dados_diarios.csv"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
HISTORICO_CSV = RESULTS_DIR / "historico.csv"
TRAIN_START, TRAIN_END = "2007-01-01", "2008-12-31"
VAL_START, VAL_END = "2009-01-01", "2009-06-30"
TEST_START, TEST_END = "2009-07-01", "2009-12-31"
FEATURES = ["lag_1", "lag_2", "lag_7", "media_7d", "dia_semana", "mes"]

ARQUIVO_INTERNO = "household_power_consumption.txt"
COLUNAS_FONTE = ["Date", "Time", "Global_active_power"]
INICIO_RECORTE, FIM_RECORTE = "2007-01-01", "2009-12-31"
MINUTOS_DIA = 1440
