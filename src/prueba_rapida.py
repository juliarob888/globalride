"""Prueba rápida: entrena y compara todos los modelos usando los módulos de src/.
Ejecutar desde la raíz del proyecto:  python -m src.prueba_rapida
"""
import warnings
warnings.filterwarnings("ignore")  # oculta avisos de convergencia del perceptrón

from src import datos, modelo, evaluacion

df = datos.cargar("data/datos_limpios.csv")
X_train, X_test, y_train, y_test = datos.separar(df)
print("Entrenamiento:", X_train.shape, "| Prueba:", X_test.shape)

resultados = {"linea_base": {"f1_cv": float("nan"), **evaluacion.linea_base(X_test, y_test)}}
for nombre, constructor in modelo.MODELOS.items():
    m = constructor()
    cv = evaluacion.validacion_cruzada(m, X_train, y_train)
    m.fit(X_train, y_train)
    resultados[nombre] = {"f1_cv": cv["media"], **evaluacion.evaluar_clasificacion(m, X_test, y_test)}

print(evaluacion.tabla_comparativa(resultados))
print("\nModelo seleccionado:", modelo.MODELO_SELECCIONADO)
