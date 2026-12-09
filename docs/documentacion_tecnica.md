# GlobalRide: predicción de matches de carpool universitario

**Autora:** Julia Robledo Esparza · **Equipo:** Julia Robledo Esparza y María José Sánchez Aguilera  
**Materia:** Programación y Machine Learning, Global University · **Profesor:** Omar Velázquez  
**Fecha:** 9 de diciembre de 2026 · **Repositorio:** https://github.com/juliarob888/globalride

---

## 1. Problema

Muchos alumnos de Global University (Aguascalientes) no tienen auto, son foráneos o gastan bastante a la semana en Uber, DiDi o camión. Al mismo tiempo, otros alumnos van diario en carro con lugares libres y el estacionamiento del campus se satura. En la encuesta que aplicamos, 19 de 32 alumnos no tienen auto y 10 de los 13 que sí tienen estarían dispuestos a llevar a alguien en su ruta.

**GlobalRide** es una app de carpool solo para alumnos de la universidad. El conductor publica un trayecto que ya iba a hacer (zona de salida, hora y asientos libres) y el pasajero le pide un lugar a cambio de una cooperación para gasolina. No es un servicio de taxi.

**Qué decide la predicción.** Para cada posible pareja conductor–pasajero, el modelo estima la probabilidad de que el viaje sea un **match exitoso**: que el viaje se concrete y ambos se califiquen con 4 o 5 estrellas. La app usa esa probabilidad para **ordenar los conductores que se le recomiendan al pasajero** (y los pasajeros que se le muestran al conductor). La decisión final de aceptar o rechazar el viaje siempre la toman las dos personas.

## 2. Datos y su origen

**Fuente 1: encuesta real (propia).** Encuesta de Google Forms aplicada por el equipo a alumnos de Global University entre el **16 de noviembre y el 5 de diciembre de 2026**. Tiene **32 respuestas y 10 preguntas cerradas** (archivo `data/encuesta_respuestas.csv`).

| Pregunta (columna) | Respuestas posibles |
|---|---|
| `medio_transporte` | Auto propio, Uber/DiDi/taxi, camión, me llevan, a pie o bici, otro |
| `zona` | Norte, Sur, Oriente, Poniente, Centro, Otra |
| `dias_clase` | Lunes a viernes, solo algunos días, sábados |
| `hora_salida` | 6 rangos, de "antes de 7:00 am" a "6:00 a 7:00 pm" |
| `gasto_semanal` | Menos de \$100, \$100–300, \$300–500, más de \$500 |
| `tiene_auto` | No tengo auto, sí a veces, sí con frecuencia, tengo pero no llevaría |
| `aporte_gasolina` | No aportaría, menos de \$10, \$10–20, \$20–30, más de \$30 |
| `lugares_libres` | 1, 2, 3, 4 o más, no aplica |
| `comodidad_1a5` | Escala de 1 a 5 para viajar con alguien de la universidad que no conoce |
| `preocupaciones` | Seguridad, horarios, no conocer a la persona, pagar gasolina, otros |

**Fuente 2: viajes simulados a partir de la encuesta.** Con 32 respuestas no se puede entrenar un modelo, y la encuesta no dice si un viaje terminó en match. Por eso `src/preparar_datos.py` simula **1,000 solicitudes de viaje** (semilla 42). Toma de la encuesta las **proporciones reales** de zona, hora de salida, días, asientos libres y cooperación. El resto de las variables usa los supuestos documentados en el avance 2.

`data/datos_limpios.csv` tiene **1,000 filas y 12 columnas**:

| Variable | Tipo | Descripción | Origen |
|---|---|---|---|
| `zona_origen` | texto | Zona de salida del pasajero | Encuesta (47 % Norte) |
| `zona_destino` | texto | Campus de destino (Centro o Norte) | Supuesto |
| `distancia_km` | número | Distancia del trayecto | Supuesto (media 9 km) |
| `desviacion_ruta_min` | número | Minutos extra que se desvía el conductor | Supuesto |
| `hora_salida` | número | Hora de salida en decimal (7.5 = 7:30) | Encuesta |
| `diferencia_horaria_min` | número | Diferencia entre la hora del conductor y la del pasajero | Supuesto |
| `dia_semana` | texto | Lunes a sábado | Encuesta |
| `asientos_disponibles` | entero | Lugares libres del conductor (1 a 4) | Encuesta |
| `cooperacion_mxn` | número | Pesos que aporta el pasajero para gasolina | Encuesta (media 20.5) |
| `calificacion_conductor` | número | Promedio de estrellas del conductor en viajes **anteriores** | Supuesto |
| `viajes_previos_pasajero` | entero | Viajes que el pasajero ya hizo en la app | Supuesto |
| `match_exitoso` | 0/1 | **Variable objetivo**: 1 = viaje concretado y ambos califican con 4 o 5 estrellas | Regla simulada |

**Regla de la etiqueta.** Se calcula un puntaje que sube con buena calificación, viajes previos, varios asientos y salida desde el Centro, y baja con desviación, diferencia de horario y una cooperación lejana a la "justa" (unos 3 pesos por km). La probabilidad de match es la función logística de ese puntaje y el resultado se sortea con esa probabilidad. Por eso hay una parte de **azar** que ningún modelo puede predecir.

**Permiso de uso y datos personales.** La encuesta es propia del equipo y las respuestas fueron voluntarias y anónimas. **No se pidió nombre, correo, teléfono ni matrícula**, así que el archivo no contiene datos personales que identifiquen a alguien; solo se eliminó la marca de tiempo de Google Forms. Los viajes simulados no corresponden a personas reales. La app sí guarda datos personales de sus usuarios (correo institucional, nombre, matrícula y teléfono), pero esos datos **no se usan para entrenar el modelo**. Se protegen con aviso de privacidad y consentimiento al crear la cuenta, la clave se guarda cifrada y la base de datos nunca se sube a GitHub (`*.db` y `secrets.toml` están en `.gitignore`).

## 3. Preparación

Todo lo hace `src/preparar_datos.py` en un solo comando:

1. **Lectura de la encuesta** y cálculo de proporciones por respuesta.
2. **Simulación** de 1,000 viajes con "suciedad" realista: 40 duplicados, 43 faltantes en `cooperacion_mxn`, 30 faltantes en `calificacion_conductor`, zonas en mayúsculas y días con espacios extra.
3. **Limpieza:** se quitan los 40 duplicados (de 1,040 a 1,000 filas), se normaliza el texto (minúsculas o tipo título, sin espacios) y la hora `"07:30"` se convierte a número decimal (7.5).
4. **Valores faltantes:** se rellenan con la **mediana** de su columna. No se eliminan filas.

Dentro del modelo (`src/modelo.py`), el preprocesamiento va en un `Pipeline` con `ColumnTransformer`, para que viaje junto con el modelo al guardarlo:

- **Codificación:** `OneHotEncoder(handle_unknown="ignore")` para `zona_origen`, `zona_destino` y `dia_semana`.
- **Escalado:** `StandardScaler` para las 8 variables numéricas.

**División:** 80 % entrenamiento (800 viajes) y 20 % prueba (200), **estratificada** por `match_exitoso` y con `random_state=42` (`src/datos.py`). La validación cruzada y la elección del modelo usan **solo** el conjunto de entrenamiento, para no hacer trampa con la prueba. `calificacion_conductor` es el promedio de viajes **anteriores**, para evitar fuga de datos.

Proporción de la etiqueta: 57.6 % match y 42.4 % sin match.

## 4. Modelos probados

Todos usan el mismo preprocesamiento y la misma partición (`src/modelo.py`).

| Modelo | Hiperparámetros | Por qué se probó |
|---|---|---|
| Línea base (sin ML) | Hay match si la desviación es de 3 min o menos | Referencia mínima: el ML debe superarla |
| Regresión logística | `max_iter=1000` | Modelo simple e interpretable; la etiqueta se generó con una función logística |
| Naive Bayes gaussiano | Por defecto | Rápido y con pocos datos; supone variables independientes |
| Árbol de decisión | `max_depth=5`, `random_state=42` | Reglas fáciles de explicar al comité |
| Árbol podado | `ccp_alpha=0.00748` elegido por validación cruzada | Ver si la poda reduce el sobreajuste del árbol |
| Bosque aleatorio | `n_estimators=300`, `random_state=42` | Capta relaciones no lineales y suele ser robusto |
| Perceptrón multicapa | 1 capa oculta de 64 neuronas, `max_iter=500` | Probar una red neuronal sencilla |

## 5. Resultados

Métricas de la clase positiva (match = 1). `f1_cv` es el F1 promedio en validación cruzada estratificada de 5 pliegues con el conjunto de entrenamiento; las demás columnas son sobre los 200 viajes de prueba.

| Modelo | F1 (VC) | Exactitud | Precisión | Recall | F1 (prueba) |
|---|---|---|---|---|---|
| Línea base | — | 0.555 | 0.651 | 0.487 | 0.557 |
| **Regresión logística** | **0.741** | **0.680** | **0.686** | **0.817** | **0.746** |
| Naive Bayes | 0.689 | 0.675 | 0.698 | 0.765 | 0.730 |
| Árbol (profundidad 5) | 0.680 | 0.620 | 0.640 | 0.774 | 0.701 |
| Árbol podado | 0.684 | 0.640 | 0.657 | 0.783 | 0.714 |
| Bosque aleatorio (300) | 0.691 | 0.675 | 0.692 | 0.783 | 0.735 |
| Perceptrón multicapa | 0.659 | 0.625 | 0.664 | 0.704 | 0.684 |

**Validación cruzada del modelo seleccionado:** F1 = **0.7414 ± 0.0123** en 5 pliegues. La desviación es baja, así que el resultado es estable.

**Matriz de confusión** (regresión logística, 200 viajes de prueba):

|  | Predice sin match | Predice match |
|---|---|---|
| **Real: sin match (85)** | 42 verdaderos negativos | **43 falsos positivos** |
| **Real: match (115)** | 21 falsos negativos | 94 verdaderos positivos |

**Justificación de la selección.** Se eligió la **regresión logística** porque tiene el mayor F1 en validación cruzada (0.741), la métrica que se fijó antes de ver la prueba. También es la mejor en la prueba (0.746) y supera a la línea base por casi 0.19 de F1. Además es el modelo más fácil de explicar: cada variable tiene un peso que se puede revisar. Como lo eligió la validación cruzada y no la prueba, la métrica de prueba es una estimación honesta.

**Comparación con el avance 3.** Con los datos totalmente supuestos del avance 3, la regresión logística llegaba a F1 = 0.8015. Con las proporciones reales de la encuesta baja a **0.746** y **no alcanza la meta de F1 ≥ 0.80**. La causa principal es que los alumnos aportarían menos de lo supuesto (20.5 pesos en promedio contra 30, y 3 de 32 no aportarían nada). Eso genera más viajes con cooperación injusta, que son más difíciles de predecir.

**Reproducibilidad.** El cuaderno `notebooks/proyecto_final.ipynb` se ejecutó en Colab con "Ejecutar todo" tras desconectar y eliminar el entorno: 0 celdas fallidas y el mismo F1 = 0.7460 que en local (diferencia 0.0000).

## 6. Limitaciones

**Tres casos donde el modelo falla** (tomados del cuaderno, sección 4):

1. **Falso positivo (prob. 0.865).** Pasajero del Centro al campus Centro, 14.7 km, desviación de 2.2 min, conductor con 4.82 estrellas y 5 viajes previos, pero **cooperación de 7 pesos**. Para esa distancia lo justo serían unos 44 pesos. El modelo vio todo lo demás bien y predijo match, pero no hubo. La regresión logística es lineal y no capta bien la relación "cooperación contra distancia".
2. **Falso negativo (prob. 0.083).** Pasajero del Norte, desviación de 10 min, **42 min de diferencia de horario**, conductor con 3.54 estrellas y cooperación de 6 pesos. Todo apuntaba a que no habría match y sí lo hubo. Lo explica el componente de azar de la etiqueta: ningún modelo puede adivinar estos casos.
3. **Falso positivo (prob. 0.850).** Pasajero de "Otra" zona al Centro, desviación de 0.9 min, horario casi igual y conductor de 5 estrellas, pero **cooperación de 0 pesos** (respuesta "No aportaría", que sí aparece en la encuesta). Igual que en el caso 1, el modelo le da poco peso a una cooperación injusta.

**Qué datos no vio el modelo**

- **Ningún viaje real.** Solo 5 variables vienen de la encuesta; la etiqueta, la distancia, la desviación, la calificación y los viajes previos son supuestos.
- **Pocas respuestas y desbalanceadas:** 32 respuestas, 15 del Norte y solo 3 por zona en Centro, Poniente y Otra. El modelo vio pocos ejemplos de esas zonas.
- **Factores que la encuesta sí midió pero no entraron al modelo:** comodidad de viajar con desconocidos y preocupaciones de seguridad.
- **Otros factores reales que no están:** tráfico, clima, cancelaciones de último momento, género o preferencias de los usuarios, días de examen y vacaciones.

**Suposiciones del modelo**

- Que la regla simulada de la etiqueta se parece a cómo deciden los alumnos reales. Por eso las métricas miden qué tan bien el modelo **reproduce esa regla**, no el comportamiento real.
- Que los hábitos de los 32 encuestados representan a toda la universidad.
- Que los viajes son independientes entre sí. En la realidad, un mal viaje puede hacer que alguien deje de usar la app.

## 7. Riesgos éticos y de sesgo

**Quién se puede ver afectado por un error**

- **Pasajeros sin auto**, que son justamente los que más necesitan la app: muchos son foráneos o tienen poco presupuesto. Si el modelo les recomienda un viaje que falla, se quedan sin transporte o llegan tarde a clase.
- **Alumnos de zonas con pocas respuestas** (Poniente, Centro, Otra): el modelo aprendió con muy pocos ejemplos de ellos. En prueba, el F1 en Poniente fue de solo **0.40** (16 viajes) contra **0.78** en el Norte (105 viajes). Con tan pocos casos el número no es exacto, pero muestra que el modelo puede ser peor para quienes salen de esas zonas.
- **Pasajeros que pueden aportar poco o nada:** el modelo aprendió que cooperar poco baja la probabilidad de match, así que podría poner al final de la lista a estudiantes con menos dinero y dejarlos con menos opciones.
- **Conductores nuevos o con calificación baja:** si salen al final de la lista, pueden quedarse sin viajes y nunca mejorar su calificación (círculo vicioso).

**Sesgos heredados de los datos**

- **Sesgo de muestra:** casi la mitad de las respuestas son del Norte, y la encuesta la contestaron personas cercanas al equipo, no una muestra al azar.
- **Sesgo de la regla simulada:** la etiqueta suma puntos por salir del Centro (+0.6). El modelo aprendió esa preferencia, y en los datos el Centro tiene 71.8 % de matches contra 43.0 % en Poniente. Esa ventaja la pusimos nosotras como supuesto; no está comprobada con datos reales.
- **Sesgo económico:** la cooperación pesa en la predicción, así que el modelo puede favorecer a quienes pueden pagar más.

**Costo de cada error**

- **Falso positivo** (el modelo dice "match" y el viaje falla): el pasajero confía en el viaje, deja de buscar otra opción y se puede quedar esperando, llegar tarde a un examen o pagar un Uber de último momento. También aumenta el riesgo de viajar con alguien con quien no hubo acuerdo claro, y la gente pierde confianza en la app.
- **Falso negativo** (el modelo dice "no match" y sí habría funcionado): se pierde una buena opción. El pasajero usa su transporte de siempre, que ya conocía. Cuesta dinero, pero no lo deja varado.

**En GlobalRide el falso positivo es el error más grave**, porque deja a una persona sin transporte después de haber confiado en la recomendación, y en un carpool también toca la seguridad (la principal preocupación en la encuesta fue "mi seguridad" y "no conocer a la persona"). Esto es importante porque el modelo actual tiene **muchos falsos positivos: 43 de 85 viajes sin match** se predijeron como match (recall 0.82 contra precisión 0.69). Antes de usarlo en serio se debería subir el umbral de decisión (por ejemplo, recomendar solo con probabilidad de 0.65 o más) para tener menos falsos positivos, aunque se pierdan algunos matches.

**Control humano recomendado**

- El modelo solo **ordena** sugerencias; nunca asigna un viaje automáticamente. El pasajero y el conductor revisan el perfil, platican por el chat y **los dos aceptan** antes de que se comparta el teléfono.
- Mostrar siempre opciones alternativas y no solo "el mejor match".
- Solo pueden entrar cuentas con correo institucional `@globaluniversity.edu.mx` (ya implementado). Se recomienda agregar calificaciones después de cada viaje y un botón para reportar problemas.
- Un administrador (la app ya tiene panel de administración) debería revisar los reportes y las métricas por zona cada mes, para detectar si algún grupo recibe peores recomendaciones.

## 8. Uso responsable

**Para qué SÍ debe usarse**

- Para ordenar sugerencias de viaje compartido entre alumnos de Global University y ahorrarles tiempo al buscar.
- Como prototipo académico, para mostrar cómo podría funcionar un emparejamiento con ML.

**Para qué NO debe usarse**

- Para decidir automáticamente quién viaja con quién sin que las dos personas acepten.
- Para calificar, bloquear o sancionar a un alumno, ni para juzgar su confiabilidad fuera de la app.
- Para negar el servicio a alguien por su zona o por cuánto puede aportar.
- Como garantía de seguridad: una probabilidad alta de match **no** significa que el viaje sea seguro.
- Con usuarios reales a gran escala mientras siga entrenado con datos simulados.

**Responsables.** El equipo de GlobalRide (Julia Robledo Esparza y María José Sánchez Aguilera) es responsable del modelo, de documentar sus límites y de revisarlo. La decisión de aceptar cada viaje es de los usuarios. Si la universidad adopta la app, un responsable designado por la institución debería supervisar su uso y el manejo de datos personales conforme a la LFPDPPP.

## 9. Trabajo futuro

1. **Juntar viajes reales desde la app** (con consentimiento) con el resultado de cada match y las calificaciones, y reentrenar con ellos. Es lo más importante, porque hoy la etiqueta es simulada y nada garantiza que el modelo funcione con personas reales.
2. **Reducir los falsos positivos:** ajustar el umbral de decisión, agregar una variable que mida qué tan justa es la cooperación (cooperación menos 3 pesos por km) y volver a probar modelos no lineales. Después, actualizar el modelo que usa la app (`modelo_globalride.joblib`, que todavía es el del avance 3).
3. **Ampliar y balancear la encuesta:** llegar a 100 respuestas o más con más alumnos de Poniente, Sur, Centro y zona metropolitana, y medir el F1 por zona en cada versión para vigilar el sesgo.

## 10. Reproducción

**En Colab (recomendado):** abre el cuaderno y usa *Entorno de ejecución → Ejecutar todo*. La primera celda clona el repositorio e instala las dependencias.
https://colab.research.google.com/github/juliarob888/globalride/blob/master/notebooks/proyecto_final.ipynb

**En local (Linux o macOS, Python 3.11 o superior):**

```bash
git clone https://github.com/juliarob888/globalride.git
cd globalride
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.preparar_datos    # regenera data/datos_crudos.csv y data/datos_limpios.csv a partir de la encuesta
python -m src.prueba_rapida     # entrena los 6 modelos e imprime la tabla comparativa
```

Resultado esperado: `regresion_logistica` con F1 = 0.7460 en prueba.

**App web:** `streamlit run app_globalride.py` (versión publicada: https://globalride-ags.streamlit.app/). Los detalles de la app y su base de datos están en `docs/app_globalride.md`.
