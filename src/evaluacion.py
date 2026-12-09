"""Métricas y comparación de modelos del proyecto GlobalRide."""
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from src.datos import SEMILLA


def _metricas(y_real, pred) -> dict:
    """Calcula las 4 métricas para la clase positiva (match_exitoso = 1)."""
    return {
        "exactitud": accuracy_score(y_real, pred),
        "precision": precision_score(y_real, pred, zero_division=0),
        "recall": recall_score(y_real, pred, zero_division=0),
        "f1": f1_score(y_real, pred, zero_division=0),
    }


def evaluar_clasificacion(modelo, X_test, y_test) -> dict:
    """Evalúa un modelo ya entrenado con los datos de prueba."""
    return _metricas(y_test, modelo.predict(X_test))


def linea_base(X_test, y_test) -> dict:
    """Regla simple sin ML: hay match si el conductor se desvía 3 minutos o menos."""
    pred = (X_test["desviacion_ruta_min"] <= 3).astype(int)
    return _metricas(y_test, pred)


def validacion_cruzada(modelo, X, y, metrica: str = "f1", k: int = 5) -> dict:
    """F1 promedio en validación cruzada estratificada (solo con entrenamiento)."""
    cv = StratifiedKFold(k, shuffle=True, random_state=SEMILLA)
    puntajes = cross_val_score(modelo, X, y, cv=cv, scoring=metrica)
    return {"media": float(np.mean(puntajes)), "desviacion": float(np.std(puntajes))}


def matriz_confusion(modelo, X_test, y_test):
    """Devuelve la matriz [[VN, FP], [FN, VP]]."""
    return confusion_matrix(y_test, modelo.predict(X_test))


def tabla_comparativa(resultados: dict) -> pd.DataFrame:
    """resultados: {nombre_modelo: dict_de_metricas}"""
    return pd.DataFrame(resultados).T.round(4)
