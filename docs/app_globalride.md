# GlobalRide: la app web

Detalle de la app de Streamlit (`app_globalride.py`, `ags_datos.py`, `db.py`) que usa el modelo de Machine Learning. Este texto venía del README de los avances anteriores.

Versión publicada: https://globalride-ags.streamlit.app/ · Ejecutar en local: `streamlit run app_globalride.py`

La app carga `modelo_globalride.joblib` y usa `predict_proba` para ordenar los matches de cada pasajero o conductor. Ese archivo todavía es el modelo del avance 3; actualizarlo con el modelo entrenado con los datos de la encuesta está en el trabajo futuro (ver `documentacion_tecnica.md`, sección 9).

## La app

- **Cuenta**: se crea una sola vez (correo institucional `@globaluniversity.edu.mx`, nombre, matrícula, teléfono de 10 dígitos y una clave). La clave se guarda cifrada (PBKDF2 con sal), nunca en texto.
- **Entrar de nuevo**: el teléfono queda recordado; solo se pide la clave (en iPhone, Safari puede llenarla con Face ID desde el llavero). Tras 5 intentos fallidos hay que esperar 60 s.
- **Un solo teléfono por cuenta**: si la cuenta está abierta en otro teléfono no deja entrar; con la clave correcta se puede cerrar la sesión del otro teléfono (por si se pierde). Cerrar sesión libera el teléfono.
- **Busco ride** (3 pasos): eliges dónde te recogen (lista de puntos de encuentro, escribiendo tu colonia, con el GPS del celular o tocando el mapa), cuándo vas, y ves tus **matches**: conductores reales cuya ruta pasa cerca, ordenados por la probabilidad que calcula el modelo de ML.
- **Doy ride** (3 pasos): eliges de dónde sales, cuándo y cuántos lugares tienes; la app traza tu ruta, marca los puntos de encuentro y los estudiantes reales que pidieron ride sobre ella, y puedes **ofrecerles ride**.
- **💬 Matches**: cada match (pendiente → aceptado/rechazado) tiene un **chat** dentro de la app. Al aceptarse, se muestra el teléfono con botones para **llamar** o escribir por **WhatsApp**.
- **Tarifa**: `(gasolina del viaje + $0.90/km de desgaste) / ocupantes + $5`, mínimo \$15. El precio por litro se edita en la barra lateral (referencia Ags: Magna \$23.79, Premium \$25.94, enero 2026).
- Las rutas por calles vienen de OSRM (OpenStreetMap); sin internet se usa una estimación. Las coordenadas de campus y puntos son aproximadas y los conductores/pasajeros mostrados son de demostración.

## Base de datos

`db.py` guarda en dos tablas:

- **usuarios**: correo, nombre, matrícula, teléfono, rol, primer y último acceso, número de accesos.
- **viajes**: cada ride pedido o publicado. Para el pasajero, dónde está y dónde lo recogen; para el conductor, de dónde sale, su ruta y los puntos donde puede recoger (JSON).
- **matches**: pasajero + conductor emparejados, quién lo inició, punto de recogida, probabilidad de la IA y estado.
- **mensajes**: el chat de cada match.

Campus único: **Global University**, Av. Independencia 2134, Trojes de Alonso, CP 20116, Aguascalientes.

Por defecto se usa SQLite (`globalride.db`, ignorado por git). En Streamlit Cloud ese archivo se borra al reiniciar la app; para que los datos sean permanentes, agrega en **Settings → Secrets**:

```toml
DATABASE_URL = "postgresql://usuario:contraseña@host:5432/postgres"   # p. ej. Supabase
ADMIN_EMAILS = ["tu.correo@globaluniversity.edu.mx"]                   # quién ve el panel 🛠️
```
