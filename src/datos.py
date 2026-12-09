"""Carga y preparación de datos del proyecto GlobalRide."""
import pandas as pd
from sklearn.model_selection import train_test_split

# Variable que el modelo aprende a predecir (1 = match exitoso, 0 = no)
COLUMNA_OBJETIVO = "match_exitoso"

# Columnas que no entran al modelo (por ahora ninguna: los IDs ya no están en el CSV)
COLUMNAS_EXCLUIR = []

# Columnas de texto que se convierten con OneHotEncoder dentro del Pipeline
CATEGORICAS = ["zona_origen", "zona_destino", "dia_semana"]

# Semilla única del proyecto para que todo se pueda reproducir
SEMILLA = 42


def cargar(ruta: str) -> pd.DataFrame:
    """Lee el CSV limpio y valida que tenga la columna objetivo."""
    df = pd.read_csv(ruta)
    if COLUMNA_OBJETIVO not in df.columns:
        raise ValueError(f"Falta la columna objetivo '{COLUMNA_OBJETIVO}'")
    return df


def separar(df: pd.DataFrame, semilla: int = SEMILLA):
    """Devuelve X_train, X_test, y_train, y_test con división 80/20 estratificada."""
    X = df.drop(columns=[COLUMNA_OBJETIVO] + COLUMNAS_EXCLUIR, errors="ignore")
    y = df[COLUMNA_OBJETIVO]
    estratificar = y if y.nunique() <= 20 else None
    return train_test_split(X, y, test_size=0.2, random_state=semilla, stratify=estratificar)
