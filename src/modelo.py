"""Construcción de los modelos comparados en el proyecto GlobalRide.

Todos los modelos usan el mismo preprocesamiento dentro de un Pipeline:
OneHotEncoder para las columnas de texto y StandardScaler para las numéricas.
Así el preprocesamiento viaja junto con el modelo cuando se guarda con joblib.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from src.datos import CATEGORICAS, SEMILLA

# Columnas numéricas del CSV limpio (todas las que no son categóricas ni la etiqueta)
NUMERICAS = ["distancia_km", "desviacion_ruta_min", "hora_salida", "diferencia_horaria_min",
             "asientos_disponibles", "cooperacion_mxn", "calificacion_conductor",
             "viajes_previos_pasajero"]

# ccp_alpha del árbol podado: se elige con elegir_ccp_alpha() usando SOLO entrenamiento.
# Valor calculado con los datos basados en la encuesta real (dic 2026); el cuaderno lo verifica.
CCP_ALPHA = 0.00748


def preprocesamiento():
    """OneHotEncoder para texto y StandardScaler para números."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
        ("num", StandardScaler(), NUMERICAS),
    ])


def armar(clf):
    """Une el preprocesamiento con un clasificador en un solo Pipeline."""
    return Pipeline([("prepro", preprocesamiento()), ("clf", clf)])


def construir_regresion_logistica():
    """Regresión logística: modelo lineal e interpretable (el seleccionado)."""
    return armar(LogisticRegression(max_iter=1000))


def construir_naive_bayes():
    """Naive Bayes gaussiano: rápido y funciona con pocos datos."""
    return armar(GaussianNB())


def construir_arbol():
    """Árbol de decisión limitado a profundidad 5 para no sobreajustar."""
    return armar(DecisionTreeClassifier(max_depth=5, random_state=SEMILLA))


def construir_arbol_podado(ccp_alpha: float = None):
    """Árbol con poda; si no se da ccp_alpha usa el guardado en CCP_ALPHA."""
    alpha = CCP_ALPHA if ccp_alpha is None else ccp_alpha
    return armar(DecisionTreeClassifier(random_state=SEMILLA, ccp_alpha=alpha))


def construir_bosque(n_estimadores: int = 300):
    """Bosque aleatorio de n_estimadores árboles; capta relaciones no lineales."""
    return armar(RandomForestClassifier(n_estimators=n_estimadores, random_state=SEMILLA))


def construir_perceptron():
    """Perceptrón multicapa con una capa oculta de 64 neuronas."""
    return armar(MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=SEMILLA))


def elegir_ccp_alpha(X_train, y_train) -> float:
    """Busca el ccp_alpha con mejor F1 en validación cruzada (solo con entrenamiento)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    Xp = preprocesamiento().fit_transform(X_train)
    alphas = DecisionTreeClassifier(random_state=SEMILLA).cost_complexity_pruning_path(Xp, y_train).ccp_alphas
    alphas = np.unique(np.round(alphas[:-1], 5))[::max(1, len(alphas) // 15)]
    mejor_a, mejor_f1 = 0.0, -1
    for al in alphas:
        f1 = cross_val_score(construir_arbol_podado(al), X_train, y_train, cv=cv, scoring="f1").mean()
        if f1 > mejor_f1:
            mejor_a, mejor_f1 = al, f1
    return float(mejor_a)


# Diccionario con todos los modelos comparados: nombre -> función que lo construye
MODELOS = {
    "regresion_logistica": construir_regresion_logistica,
    "naive_bayes": construir_naive_bayes,
    "arbol_profundidad_5": construir_arbol,
    "arbol_podado": construir_arbol_podado,
    "bosque_aleatorio": construir_bosque,
    "perceptron_multicapa": construir_perceptron,
}

# Modelo elegido por mayor F1 en validación cruzada (avance 3 y datos con encuesta real)
MODELO_SELECCIONADO = "regresion_logistica"


def construir_seleccionado():
    """Construye el modelo que se usa en producción."""
    return MODELOS[MODELO_SELECCIONADO]()
