# GlobalRide: predicción de matches de carpool universitario

**Autora:** Julia Robledo Esparza · **Equipo:** Julia Robledo Esparza y María José Sánchez Aguilera  
Programación y Machine Learning, Global University · Profesor: Omar Velázquez · Diciembre 2026

GlobalRide es una app de carpool para que alumnos de Global University (Aguascalientes) compartan el trayecto al campus con una cooperación para gasolina.
Este repositorio contiene el modelo de Machine Learning que predice si una pareja conductor–pasajero tendrá un **match exitoso** (viaje concretado y bien calificado).
Se compararon 6 clasificadores con 1,000 viajes simulados a partir de 32 respuestas reales de una encuesta a alumnos.

## Resultado

| Modelo seleccionado | F1 en prueba | F1 en validación cruzada (5 pliegues) | Línea base sin ML |
|---|---|---|---|
| Regresión logística | **0.7460** | 0.7414 ± 0.0123 | 0.5572 |

La meta del proyecto era F1 ≥ 0.80 y no se alcanzó con los datos de la encuesta real. Las causas, limitaciones y riesgos están en la documentación.

📄 **Documentación técnica:** [docs/documentacion_tecnica.md](docs/documentacion_tecnica.md)  
📓 **Cuaderno en Colab:** [abrir y usar "Entorno de ejecución → Ejecutar todo"](https://colab.research.google.com/github/juliarob888/globalride/blob/master/notebooks/proyecto_final.ipynb)

## Estructura

```
globalride/
├── README.md
├── requirements.txt            # librerías con versión fija
├── data/
│   ├── encuesta_respuestas.csv # 32 respuestas reales (anónimas)
│   ├── datos_crudos.csv        # 1,040 viajes simulados con errores a propósito
│   └── datos_limpios.csv       # 1,000 viajes listos para entrenar
├── notebooks/
│   └── proyecto_final.ipynb    # cuaderno final (corre completo en Colab)
├── src/
│   ├── preparar_datos.py       # encuesta → simulación → limpieza
│   ├── datos.py                # cargar y separar 80/20
│   ├── modelo.py               # los 6 modelos y MODELO_SELECCIONADO
│   ├── evaluacion.py           # métricas, validación cruzada y tabla comparativa
│   └── prueba_rapida.py        # compara todos los modelos desde la terminal
├── docs/                       # documentación técnica, app y presentación
└── app_globalride.py, ags_datos.py, db.py, modelo_globalride.joblib   # app web (Streamlit)
```

## Ejecutar en local (Python 3.11 o superior)

```bash
git clone https://github.com/juliarob888/globalride.git
cd globalride
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.preparar_datos   # regenera los datos a partir de la encuesta
python -m src.prueba_rapida    # entrena y compara los 6 modelos
```

Debe imprimir la tabla comparativa con `regresion_logistica` en F1 = 0.7460.

**App web:** `streamlit run app_globalride.py` · Publicada en https://globalride-ags.streamlit.app/ · Detalles en [docs/app_globalride.md](docs/app_globalride.md)
