"""
preparar_datos.py - GlobalRide
Un solo comando (desde la raíz del proyecto):  python -m src.preparar_datos

1) Lee las 32 respuestas reales de la encuesta (data/encuesta_respuestas.csv).
2) Calcula de ahí las proporciones de zona, hora de salida, días, asientos y cooperación.
3) Simula 1,000 solicitudes de viaje con esas proporciones reales (data/datos_crudos.csv).
4) Limpia: duplicados, texto, tipos, faltantes.
5) Guarda data/datos_limpios.csv (12 columnas) y muestra un resumen.

Las variables que la encuesta no mide (distancia, desviación, calificación, viajes previos,
zona de destino) siguen usando los supuestos documentados en el avance 2.
"""
import numpy as np
import pandas as pd

SEMILLA = 42
N_VIAJES = 1000
RUTA_ENCUESTA = "data/encuesta_respuestas.csv"
RUTA_CRUDOS = "data/datos_crudos.csv"
RUTA_LIMPIOS = "data/datos_limpios.csv"

# Rango en horas (inicio, fin) de cada respuesta de "¿A qué hora sueles salir?"
HORAS = {
    "Antes de 7:00 am": (6.0, 7.0),
    "7:00 a 8:00 am": (7.0, 8.0),
    "8:00 a 9:00 am": (8.0, 9.0),
    "2:00 a 3:00 pm": (14.0, 15.0),
    "4:00 a 5:00 pm": (16.0, 17.0),
    "6:00 a 7:00 pm": (18.0, 19.0),
}

# Rango en pesos de cada respuesta de "¿Cuánto aportarías para la gasolina?"
APORTES = {
    "No aportaria": (0, 0),
    "Menos de $10": (5, 10),
    "$10 a $20": (10, 20),
    "$20 a $30": (20, 30),
    "Mas de $30": (30, 50),
}

# Número de asientos de cada respuesta de "¿Cuántos lugares libres llevas?"
ASIENTOS = {"1": 1, "2": 2, "3": 3, "4 o mas": 4}

DIAS_SEMANA = ["lunes", "martes", "miercoles", "jueves", "viernes"]


def proporciones(serie: pd.Series) -> pd.Series:
    """Cuenta cuántas veces sale cada respuesta y lo convierte a proporción."""
    return serie.value_counts(normalize=True)


def leer_encuesta(ruta: str) -> dict:
    """Lee la encuesta y devuelve las proporciones reales que usa la simulación."""
    enc = pd.read_csv(ruta)
    con_auto = enc[enc["lugares_libres"].isin(ASIENTOS.keys())]
    props = {
        "zona": proporciones(enc["zona"]),
        "hora": proporciones(enc["hora_salida"]),
        "aporte": proporciones(enc["aporte_gasolina"]),
        "asientos": proporciones(con_auto["lugares_libres"]),
        "sabado": (enc["dias_clase"] == "Sabados").mean(),
    }
    print(f"[encuesta] {len(enc)} respuestas reales leídas de {ruta}")
    print("  Zonas:", props["zona"].round(3).to_dict())
    return props


def elegir_rango(rng, props: pd.Series, rangos: dict, n: int) -> np.ndarray:
    """Elige una respuesta según su proporción real y un valor al azar dentro de su rango."""
    respuestas = rng.choice(props.index, n, p=props.values)
    return np.array([rng.uniform(*rangos[r]) for r in respuestas])


def simular_crudos(props: dict, ruta: str):
    """Simula 1000 solicitudes de viaje con proporciones reales y les mete suciedad."""
    rng = np.random.default_rng(SEMILLA)
    n = N_VIAJES

    # --- Variables que vienen de la encuesta real ---
    zona_origen = rng.choice(props["zona"].index, n, p=props["zona"].values)
    hora = elegir_rango(rng, props["hora"], HORAS, n)
    coop = elegir_rango(rng, props["aporte"], APORTES, n).round(0)
    asientos = rng.choice([ASIENTOS[a] for a in props["asientos"].index], n, p=props["asientos"].values)
    p_sab = props["sabado"]
    dia = rng.choice(DIAS_SEMANA + ["sabado"], n, p=[(1 - p_sab) / 5] * 5 + [p_sab])

    # --- Variables que la encuesta no mide (supuestos del avance 2) ---
    zona_destino = rng.choice(["Centro", "Norte"], n, p=[0.45, 0.55])
    distancia = np.clip(rng.normal(9, 4, n), 1, 30)
    desviacion = np.clip(rng.exponential(5, n), 0, 30)
    dif_horaria = np.clip(np.abs(rng.normal(0, 18, n)), 0, 90)
    calif = np.clip(rng.normal(4.4, 0.4, n), 3, 5).round(2)
    viajes_prev = rng.poisson(3, n)

    # Regla de la etiqueta (igual que en el avance 2): puntaje que mezcla factores + azar
    puntaje = (1.6
               - 0.16 * desviacion
               - 0.045 * dif_horaria
               + 0.9 * (calif - 4.4)
               + 0.12 * np.minimum(viajes_prev, 8)
               - 0.02 * np.abs(coop - 3 * distancia)   # cooperación justa ~ $3 por km
               + 0.1 * (asientos >= 2)
               + 0.6 * (zona_origen == "Centro"))
    prob = 1 / (1 + np.exp(-puntaje))
    match = (rng.random(n) < prob).astype(int)

    h = np.floor(hora).astype(int)
    m = ((hora - h) * 60).astype(int)
    df = pd.DataFrame({
        "zona_origen": zona_origen, "zona_destino": zona_destino,
        "distancia_km": distancia.round(1), "desviacion_ruta_min": desviacion.round(1),
        "hora_salida": [f"{a:02d}:{b:02d}" for a, b in zip(h, m)],
        "diferencia_horaria_min": dif_horaria.round(0),
        "dia_semana": dia, "asientos_disponibles": asientos,
        "cooperacion_mxn": coop, "calificacion_conductor": calif,
        "viajes_previos_pasajero": viajes_prev, "match_exitoso": match,
    })
    # Suciedad realista para practicar la limpieza
    df["cooperacion_mxn"] = df["cooperacion_mxn"].astype(float)
    df.loc[rng.choice(n, 40, replace=False), "cooperacion_mxn"] = np.nan
    df.loc[rng.choice(n, 30, replace=False), "calificacion_conductor"] = np.nan
    df.loc[rng.choice(n, 60, replace=False), "zona_origen"] = df["zona_origen"].str.upper()
    df.loc[rng.choice(n, 50, replace=False), "dia_semana"] = df["dia_semana"].str.capitalize() + " "
    duplicados = df.sample(40, random_state=SEMILLA)
    df = pd.concat([df, duplicados], ignore_index=True).sample(frac=1, random_state=SEMILLA)
    df.to_csv(ruta, index=False)
    print(f"[simulacion] {ruta} creado: {df.shape[0]} filas")


def limpiar_texto(df):
    """Quita espacios y unifica mayúsculas/minúsculas en las columnas de texto."""
    for col in ["zona_origen", "zona_destino", "dia_semana"]:
        df[col] = df[col].str.strip().str.lower()
    df["zona_origen"] = df["zona_origen"].str.title()
    df["zona_destino"] = df["zona_destino"].str.title()
    return df


def hora_a_decimal(texto):
    """Convierte una hora "07:30" a número decimal (7.5)."""
    h, m = texto.split(":")
    return round(int(h) + int(m) / 60, 2)


def main():
    """Ejecuta todo el proceso: encuesta, simulación, limpieza y guardado."""
    props = leer_encuesta(RUTA_ENCUESTA)
    simular_crudos(props, RUTA_CRUDOS)

    df = pd.read_csv(RUTA_CRUDOS)
    print("\n--- ANTES DE LIMPIAR ---")
    print("Filas y columnas:", df.shape)
    print("Duplicados:", df.duplicated().sum())
    print("Faltantes por columna:")
    print(df.isna().sum()[df.isna().sum() > 0].to_string())

    df = df.drop_duplicates()
    df = limpiar_texto(df)
    df["hora_salida"] = df["hora_salida"].apply(hora_a_decimal)
    # Faltantes: se rellenan con la mediana (no se tiran filas)
    for col in ["cooperacion_mxn", "calificacion_conductor"]:
        df[col] = df[col].fillna(df[col].median())
    df = df.reset_index(drop=True)

    df.to_csv(RUTA_LIMPIOS, index=False)
    print("\n--- DESPUES DE LIMPIAR ---")
    print("Filas y columnas:", df.shape)
    print("Faltantes totales:", int(df.isna().sum().sum()))
    print("\nProporcion de la etiqueta match_exitoso:")
    print(df["match_exitoso"].value_counts(normalize=True).round(3).to_string())
    print("\nGuardado:", RUTA_LIMPIOS)


if __name__ == "__main__":
    main()
