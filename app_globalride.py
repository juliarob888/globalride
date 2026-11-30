"""
app_globalride.py - GlobalRide: carpool para estudiantes de Global University
Un solo comando:  streamlit run app_globalride.py

1) Pantalla de acceso: correo institucional, matrícula y teléfono.
2) Mapa de Aguascalientes y alrededores: el pasajero marca dónde está y la app le
   sugiere el punto de encuentro; el conductor marca de dónde sale y ve por qué
   puntos puede pasar por pasajeros.
3) Tarifa por kilómetro según el precio de la gasolina.
4) El modelo (modelo_globalride.joblib) estima la probabilidad de match exitoso.
   Los datos de entrenamiento y los conductores de la demo son simulados.
"""
import datetime as dt
import importlib
import json
import re
import secrets
import urllib.parse

import folium
import joblib
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation, streamlit_js_eval

import ags_datos as ags
import db

# Streamlit Cloud a veces conserva en memoria la versión vieja de nuestros módulos
# después de subir cambios a GitHub. Recargarlos asegura usar siempre la versión nueva.
importlib.reload(ags)
importlib.reload(db)

st.set_page_config(page_title="GlobalRide", page_icon="🚗", layout="wide",
                   initial_sidebar_state="collapsed")

DOMINIO = "globaluniversity.edu.mx"
DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes"]

# ------------------------------------------------------------------ estilos
st.html("""<style>
@import url("https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap");
:root{
  --bg:#07070d; --card:rgba(255,255,255,.045); --borde:rgba(255,255,255,.09);
  --texto:#f4f4fb; --suave:#a3a3c2; --morado:#8b5cf6; --rosa:#ec4899; --lima:#c6f432; --cian:#22d3ee;
}
html, body, [data-testid="stAppViewContainer"]{
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(139,92,246,.28), transparent 60%),
    radial-gradient(800px 500px at 105% 10%, rgba(236,72,153,.20), transparent 60%),
    radial-gradient(700px 400px at 50% 120%, rgba(34,211,238,.12), transparent 60%),
    var(--bg) !important;
  color:var(--texto); font-family:'Inter',system-ui,sans-serif;
}
[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer, [data-testid="stToolbar"]{visibility:hidden;}
.block-container{padding-top:1.6rem; max-width:1250px;}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.02em;}
.gr-logo{font-family:'Space Grotesk'; font-weight:700; font-size:1.5rem; display:flex; align-items:center; gap:.5rem;}
.gr-logo span{background:linear-gradient(90deg,var(--morado),var(--rosa)); -webkit-background-clip:text; color:transparent;}
.gr-hero{font-family:'Space Grotesk'; font-weight:700; font-size:clamp(2.3rem,5vw,3.9rem); line-height:1.02; margin:.6rem 0 1rem;}
.gr-hero em{font-style:normal; background:linear-gradient(90deg,var(--lima),var(--cian)); -webkit-background-clip:text; color:transparent;}
.gr-sub{color:var(--suave); font-size:1.08rem; max-width:34rem;}
.gr-chips{display:flex; flex-wrap:wrap; gap:.5rem; margin:1.3rem 0;}
.gr-chip{border:1px solid var(--borde); background:var(--card); padding:.4rem .8rem; border-radius:999px; font-size:.88rem;}
.gr-stats{display:flex; gap:2rem; margin-top:1.4rem; flex-wrap:wrap;}
.gr-stats b{display:block; font-family:'Space Grotesk'; font-size:1.8rem;}
.gr-stats small{color:var(--suave);}
.gr-card{background:var(--card); border:1px solid var(--borde); border-radius:20px; padding:1.1rem 1.25rem;
  backdrop-filter:blur(12px); margin-bottom:.8rem;}
.gr-card h4{margin:0 0 .3rem;}
.gr-muted{color:var(--suave); font-size:.9rem;}
.gr-precio{font-family:'Space Grotesk'; font-weight:700; font-size:3rem; line-height:1;
  background:linear-gradient(90deg,var(--lima),var(--cian)); -webkit-background-clip:text; color:transparent;}
.gr-fila{display:flex; justify-content:space-between; padding:.35rem 0; border-bottom:1px dashed var(--borde); font-size:.93rem;}
.gr-fila:last-child{border-bottom:none;}
.gr-badge{display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.78rem; font-weight:600;}
.gr-ok{background:rgba(198,244,50,.15); color:var(--lima); border:1px solid rgba(198,244,50,.35);}
.gr-meh{background:rgba(251,191,36,.12); color:#fbbf24; border:1px solid rgba(251,191,36,.35);}
.gr-pin{background:rgba(139,92,246,.15); color:#c4b5fd; border:1px solid rgba(139,92,246,.4);}
.gr-driver{display:flex; gap:.9rem; align-items:center;}
.gr-avatar{width:46px; height:46px; border-radius:14px; display:grid; place-items:center; font-weight:700;
  background:linear-gradient(135deg,var(--morado),var(--rosa)); font-family:'Space Grotesk'; flex-shrink:0;}
.gr-bar{height:6px; border-radius:6px; background:rgba(255,255,255,.08); overflow:hidden; margin-top:.5rem;}
.gr-bar i{display:block; height:100%; background:linear-gradient(90deg,var(--rosa),var(--lima));}
.gr-paso{display:flex; gap:.6rem; align-items:center; color:var(--suave); font-size:.92rem; margin:.25rem 0;}
.gr-paso b{width:24px; height:24px; border-radius:8px; display:grid; place-items:center; background:var(--card);
  border:1px solid var(--borde); color:var(--texto); font-size:.8rem;}
[data-testid="stForm"]{background:var(--card); border:1px solid var(--borde) !important; border-radius:24px; padding:1.4rem;}
.stTextInput input, .stNumberInput input, [data-baseweb="select"]>div, .stTimeInput input{
  background:rgba(255,255,255,.05) !important; border-radius:12px !important;}
.stButton>button, [data-testid="stFormSubmitButton"]>button{
  border-radius:14px; font-weight:600; border:1px solid var(--borde); transition:transform .12s ease;}
.stButton>button[kind="primary"], [data-testid="stFormSubmitButton"]>button{
  background:linear-gradient(90deg,var(--morado),var(--rosa)) !important; border:none !important; color:white !important;}
.stButton>button:hover{transform:translateY(-1px);}
[data-testid="stMetric"]{background:var(--card); border:1px solid var(--borde); border-radius:16px; padding:.7rem 1rem;}
[data-testid="stMetricValue"]{font-family:'Space Grotesk';}
.stTabs [data-baseweb="tab-list"]{gap:.4rem;}
.stTabs [data-baseweb="tab"]{background:var(--card); border-radius:12px; padding:.4rem 1rem; border:1px solid var(--borde);}
.stTabs [aria-selected="true"]{background:linear-gradient(90deg,rgba(139,92,246,.35),rgba(236,72,153,.35));}
iframe{border-radius:20px;}
.gr-step{display:flex; gap:.8rem; align-items:center; margin:1.4rem 0 .6rem;}
.gr-step>b{width:38px; height:38px; border-radius:12px; display:grid; place-items:center; flex-shrink:0;
  font-family:'Space Grotesk'; font-size:1.1rem; background:linear-gradient(135deg,var(--morado),var(--rosa));}
.gr-step-t{font-family:'Space Grotesk'; font-weight:700; font-size:1.3rem;}
</style>""")


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_globalride.joblib")


@st.cache_data(show_spinner=False, ttl=3600)
def ruta_cache(origen, destino):
    return ags.ruta(origen, destino)


def a_decimal(t):
    return round(t.hour + t.minute / 60, 2)


def a_hora(h):
    hh = int(h)
    return f"{hh:02d}:{int(round((h - hh) * 60)) % 60:02d}"


def avisar(mensaje, globos=False):
    """Guarda un aviso, recarga la página (para que todo se actualice) y lo muestra al volver."""
    st.session_state["_aviso"] = (mensaje, globos)
    st.rerun()


def mostrar_aviso():
    if "_aviso" in st.session_state:
        mensaje, globos = st.session_state.pop("_aviso")
        st.toast(mensaje)
        if globos:
            st.balloons()


def iniciales(nombre):
    return "".join(p[0] for p in nombre.split()[:2]).upper() or "GR"


# ------------------------------------------------------------------ acceso
AVISO_PRIVACIDAD = """
**Aviso de privacidad**

GlobalRide es un proyecto académico de Global University, operado por Julia Robledo Esparza y María José Sánchez Aguilera.

Usamos tu correo institucional, tu nombre, tu teléfono y tu matrícula para crear tu cuenta. Usamos tu zona aproximada y tus horarios para conectarte con personas de tu comunidad y calcular compatibilidades con Machine Learning. Tu teléfono solo se comparte con tus matches confirmados.

No vendemos tus datos ni los usamos para publicidad. No guardamos datos de tarjetas ni cuentas bancarias. La cooperación para gasolina se paga directamente entre personas.

Puedes ejercer tus derechos ARCO y revocar tu consentimiento escribiendo a: [correo de privacidad].
"""

TERMINOS_CONDICIONES = """
**Términos y condiciones de GlobalRide**

**1. Qué es GlobalRide.** Una herramienta para coordinar trayectos que ya iban a realizar personas de la comunidad de Global University. No es un servicio de transporte.

**2. Quién puede usarla.** Personas mayores de 18 años con correo institucional vigente y perfil con foto.

**3. Cooperación.** Se limita a compartir el gasto de gasolina del trayecto. GlobalRide no fija tarifas, no cobra comisiones y no obtiene ganancias. El pago se hace directamente entre personas.

**4. Conductores.** Manejan conforme a la ley y son responsables de su vehículo. Deben declarar licencia y seguro vigentes.

**5. Seguridad.** Hay botón de reporte, calificaciones y la opción de compartir el viaje con un contacto de confianza. Los reportes se revisan en máximo 24 horas.

**6. Sanciones.** Según la gravedad: advertencia, suspensión temporal o baja definitiva. Incluye no pagar la cooperación acordada.

**7. Responsabilidad.** Los trayectos son acuerdos entre personas usuarias. GlobalRide no garantiza los traslados ni los pagos entre usuarios.

**8. Cambios.** Si estos términos cambian, se pedirá aceptarlos de nuevo.

**9. Ley aplicable.** Leyes de México y tribunales de Aguascalientes.
"""
def validar(correo, matricula, telefono, nombre):
    errores = []
    if not re.fullmatch(rf"[a-z0-9._-]+@{re.escape(DOMINIO)}", correo.strip().lower()):
        errores.append(f"Usa tu correo institucional (termina en @{DOMINIO}).")
    if not re.fullmatch(r"[A-Za-z0-9]{6,12}", matricula.strip()):
        errores.append("La matrícula debe tener de 6 a 12 letras o números, sin espacios.")
    tel = re.sub(r"[\s\-()]", "", telefono)
    tel = tel[3:] if tel.startswith("+52") else tel
    if not re.fullmatch(r"\d{10}", tel):
        errores.append("El teléfono debe tener 10 dígitos.")
    if len(nombre.strip()) < 2:
        errores.append("Escribe tu nombre.")
    return errores, tel


def id_dispositivo():
    """Identificador fijo de este teléfono/navegador, guardado en su memoria local.
    Sirve para recordar la cuenta y para que cada cuenta esté abierta en un solo teléfono."""
    if st.session_state.get("_disp"):
        return st.session_state["_disp"]
    js = ("(function(){try{var k='globalride_dispositivo',d=localStorage.getItem(k);"
          "if(!d){d=(window.crypto&&crypto.randomUUID)?crypto.randomUUID():"
          "(Date.now().toString(16)+Math.random().toString(16).slice(2));localStorage.setItem(k,d);}"
          "return d;}catch(e){return 'sin-memoria';}})()")
    v = streamlit_js_eval(js_expressions=js, key="gr_disp_js")
    if v == "sin-memoria":  # navegador en modo privado: solo vale para esta visita
        st.session_state["_disp"] = "tmp-" + secrets.token_hex(8)
    elif v:
        st.session_state["_disp"] = str(v)[:64]
    return st.session_state.get("_disp")


def abrir_sesion(u, disp, rol):
    db.activar_dispositivo(u["correo"], disp, rol)
    st.session_state.usuario = {"correo": u["correo"], "nombre": u["nombre"], "matricula": u["matricula"],
                                "telefono": u["telefono"], "rol": rol}
    st.session_state.pop("_transferir", None)
    st.session_state.pop("_otra_cuenta", None)
    st.rerun()


def intentar_entrar(u, disp, rol):
    """Entra solo si la cuenta no está abierta en otro teléfono."""
    activo = u.get("dispositivo_activo")
    if activo and activo != disp:
        st.session_state["_transferir"] = (u["correo"], rol)
        st.rerun()
    abrir_sesion(u, disp, rol)


def demasiados_intentos():
    bloqueo = st.session_state.get("_bloqueo_hasta")
    if bloqueo and dt.datetime.now() < bloqueo:
        st.error(f"Demasiados intentos. Espera {int((bloqueo - dt.datetime.now()).total_seconds()) + 1} "
                 "segundos e intenta de nuevo.")
        return True
    return False


def clave_incorrecta():
    st.session_state["_fallos"] = st.session_state.get("_fallos", 0) + 1
    if st.session_state["_fallos"] >= 5:
        st.session_state["_fallos"] = 0
        st.session_state["_bloqueo_hasta"] = dt.datetime.now() + dt.timedelta(seconds=60)
    st.error("Correo o clave incorrectos.")


ROLES = ["🙋 Busco ride", "🚘 Doy ride"]


def rol_de(texto):
    return "pasajero" if "Busco" in texto else "conductor"


def form_bienvenida(u, disp):
    """Teléfono conocido: solo se pide la clave."""
    with st.form("bienvenida"):
        st.markdown(f"""<div class="gr-driver" style="margin-bottom:.6rem">
          <div class="gr-avatar">{iniciales(u['nombre'])}</div>
          <div><div class="gr-step-t">Hola de nuevo, {u['nombre'].split()[0]} 👋</div>
          <span class="gr-muted">{u['correo']}</span></div></div>""", unsafe_allow_html=True)
        st.text_input("Correo", value=u["correo"], disabled=True, autocomplete="username",
                      label_visibility="collapsed")
        clave = st.text_input("Tu clave", type="password", autocomplete="current-password",
                              placeholder="Escribe tu clave")
        rol = st.radio("¿Qué vas a hacer hoy?", ROLES, horizontal=True,
                       index=1 if u.get("rol") == "conductor" else 0)
        entrar = st.form_submit_button("Entrar →", use_container_width=True)
    st.caption("💡 En iPhone: cuando Safari te ofrezca **guardar la contraseña**, acepta. "
               "Las siguientes veces la llena solito con **Face ID**.")
    if entrar and not demasiados_intentos():
        if db.verificar_clave(u["correo"], clave):
            intentar_entrar(db.usuario(u["correo"]), disp, rol_de(rol))
        else:
            clave_incorrecta()
    if st.button("No soy yo · usar otra cuenta", use_container_width=True):
        st.session_state["_otra_cuenta"] = True
        st.rerun()

@st.dialog("Términos y condiciones", width="large")
def modal_terminos(u, clave, disp):
    with st.container(height=340, border=True):
        st.markdown(TERMINOS_CONDICIONES)
    if st.button("Aceptar y crear mi cuenta", type="primary", use_container_width=True):
        if not db.crear_cuenta(u, clave):
            st.error("Ya existe una cuenta con ese correo.")
            return
        abrir_sesion(db.usuario(u["correo"]), disp, u["rol"])

def form_crear(disp):
    with st.form("crear"):
        st.caption("Solo la primera vez. Después solo te pediremos tu clave.")
        correo = st.text_input("Correo institucional", placeholder=f"tu.matricula@{DOMINIO}",
                               autocomplete="username")
        nombre = st.text_input("¿Cómo te llamas?", placeholder="Nombre y apellido")
        c1, c2 = st.columns(2)
        matricula = c1.text_input("ID / matrícula", placeholder="Ej. GU24AB0000")
        telefono = c2.text_input("Teléfono", placeholder="449 123 4567")
        c3, c4 = st.columns(2)
        clave = c3.text_input("Crea una clave", type="password", autocomplete="new-password",
                              placeholder="Mínimo 6 caracteres")
        clave2 = c4.text_input("Repite la clave", type="password", autocomplete="new-password")
        rol = st.radio("¿Qué vas a hacer hoy?", ROLES, horizontal=True)
        acepto = st.checkbox("Acepto compartir mi teléfono solo con mis matches confirmados.")
        acepta_aviso = st.checkbox("He leído el aviso de privacidad y acepto el tratamiento de mis datos.")
        crear = st.form_submit_button("Crear mi cuenta →", use_container_width=True)
    if crear:
        errores, tel = validar(correo, matricula, telefono, nombre)
        if not acepta_aviso:
            errores.append("Marca la casilla del aviso de privacidad para continuar.")
        if len(clave) < 6:
            errores.append("La clave debe tener al menos 6 caracteres.")
        elif clave != clave2:
            errores.append("Las dos claves no coinciden.")
        if not acepto:
            errores.append("Debes aceptar el uso de tu teléfono para coordinar viajes.")
        if errores:
            for e in errores:
                st.error(e)
            return
        u = {"correo": correo.strip().lower(), "nombre": nombre.strip().title(),
             "matricula": matricula.strip().upper(), "telefono": tel, "rol": rol_de(rol)}
        if db.usuario(u["correo"]):
            st.error("Ya existe una cuenta con ese correo. Entra en la pestaña **🔑 Ya tengo cuenta**.")
            return
        modal_terminos(u, clave, disp)


def form_entrar(disp):
    with st.form("entrar"):
        correo = st.text_input("Correo institucional", placeholder=f"tu.matricula@{DOMINIO}",
                               autocomplete="username")
        clave = st.text_input("Clave", type="password", autocomplete="current-password")
        rol = st.radio("¿Qué vas a hacer hoy?", ROLES, horizontal=True, key="rol_entrar")
        entrar = st.form_submit_button("Entrar →", use_container_width=True)
    if entrar and not demasiados_intentos():
        u = db.verificar_clave(correo.strip().lower(), clave)
        if u:
            intentar_entrar(u, disp, rol_de(rol))
        else:
            clave_incorrecta()


def aviso_otro_telefono(disp):
    correo, rol = st.session_state["_transferir"]
    st.error("🔒 **Tu cuenta ya está abierta en otro teléfono.** Por seguridad, cada cuenta solo puede "
             "estar abierta en un teléfono a la vez.")
    st.markdown("Cierra sesión en el otro teléfono y vuelve a intentar. Si ya no lo tienes a la mano "
                "(o lo perdiste), puedes cerrarla desde aquí:")
    a, b = st.columns(2)
    if a.button("Cerrar la sesión del otro teléfono y entrar aquí", type="primary", use_container_width=True):
        abrir_sesion(db.usuario(correo), disp, rol)
    if b.button("Cancelar", use_container_width=True):
        st.session_state.pop("_transferir", None)
        st.rerun()


def pantalla_acceso():
    mostrar_aviso()
    disp = id_dispositivo()
    izq, der = st.columns([1.15, 1], gap="large")
    with izq:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:12px;"><svg width="48" height="48" viewBox="0 0 56 56"><rect width="56" height="56" rx="14" fill="#8B5CF6"/><path d="M8 40 C16 40, 20 30, 28 30 S40 22, 48 22" stroke="#2DD4BF" stroke-width="3" fill="none" stroke-linecap="round"/><circle cx="8" cy="40" r="3" fill="#2DD4BF"/><circle cx="48" cy="22" r="3" fill="#2DD4BF"/><path d="M16 28 L19 21 Q20 19 22 19 L34 19 Q36 19 37 21 L40 28 L40 34 L16 34 Z" fill="#FFFFFF"/><rect x="21" y="23" width="14" height="4" rx="1" fill="#8B5CF6"/><circle cx="21" cy="35" r="3" fill="#8B5CF6"/><circle cx="35" cy="35" r="3" fill="#8B5CF6"/></svg><span style="font-size:22px;font-weight:800;color:#FFFFFF;">GlobalRide</span></div>
        <div class="gr-hero">Llega a la uni<br>sin gastar <em>de más.</em></div>
        <p class="gr-sub">Comparte ride con gente de tu universidad. Tú marcas dónde estás,
        nosotros te decimos dónde te recogen y cuánto te toca poner de gas. Sin sorpresas.</p>
        <div class="gr-chips">
          <span class="gr-chip">🎓 Solo comunidad Global University</span>
          <span class="gr-chip">📍 Toda Ags + Jesús María + SFR</span>
          <span class="gr-chip">⛽ Tarifa justa por km</span>
          <span class="gr-chip">🤖 Match con IA</span>
        </div>
        <div class="gr-stats">
          <div><b>16</b><small>puntos de encuentro</small></div>
          <div><b>1</b><small>campus · Av. Independencia</small></div>
          <div><b>desde $15</b><small>por viaje, según km y gas</small></div>
        </div>
        """, unsafe_allow_html=True)
        with st.expander("Aviso de privacidad"):
            st.markdown(AVISO_PRIVACIDAD)

    with der:
        if not disp:
            st.info("⏳ Preparando tu cuenta en este teléfono…")
            if st.button("¿No carga? Toca aquí"):
                st.session_state["_disp"] = "tmp-" + secrets.token_hex(8)
                st.rerun()
            return
        if st.session_state.get("_transferir"):
            aviso_otro_telefono(disp)
            return
        recordado = None if st.session_state.get("_otra_cuenta") else db.correo_de_dispositivo(disp)
        u = db.usuario(recordado) if recordado else None
        if u and u.get("clave_hash"):
            form_bienvenida(u, disp)
            return
        st.markdown("### Bienvenida/o a GlobalRide")
        t_crear, t_entrar = st.tabs(["✨ Crear cuenta", "🔑 Ya tengo cuenta"])
        with t_crear:
            form_crear(disp)
        with t_entrar:
            form_entrar(disp)


# ------------------------------------------------------------------ mapa
def mapa_base(alto_zoom=12):
    m = folium.Map(location=ags.CENTRO_AGS, zoom_start=alto_zoom, tiles=None, control_scale=True)
    for nombre, capa in [("Google Maps", "m"), ("Google Satélite", "s"), ("Google Híbrido", "y")]:
        folium.TileLayer(tiles=f"https://mt1.google.com/vt/lyrs={capa}&x={{x}}&y={{y}}&z={{z}}&hl=es",
                         attr="Map data © Google", name=nombre, max_zoom=20).add_to(m)
    folium.LayerControl(position="topright").add_to(m)
    for nombre, c in ags.CAMPUS.items():
        folium.Marker(c["coord"], tooltip=f"🎓 {nombre} · {c['direccion']}",
                      icon=folium.DivIcon(html=_pin("🎓", "#8b5cf6", 38), icon_size=(38, 38),
                                          icon_anchor=(19, 19))).add_to(m)
    for p in ags.PUNTOS:
        folium.Marker(p["coord"], tooltip=f"📍 {p['nombre']} · {p['zona']}",
                      icon=folium.DivIcon(html=_pin("", "#22d3ee", 14), icon_size=(14, 14),
                                          icon_anchor=(7, 7))).add_to(m)
    return m


def _pin(emoji, color, tam):
    return (f'<div style="width:{tam}px;height:{tam}px;border-radius:50%;background:{color};'
            f'display:grid;place-items:center;font-size:{tam * .5}px;'
            f'box-shadow:0 0 0 4px {color}44,0 0 18px {color};border:2px solid #fff;">{emoji}</div>')


def link_google_maps(origen, destino, paradas=()):
    """Liga para abrir la ruta en Google Maps (app o web), con paradas opcionales."""
    url = ("https://www.google.com/maps/dir/?api=1&travelmode=driving"
           f"&origin={origen[0]},{origen[1]}&destination={destino[0]},{destino[1]}")
    if paradas:
        url += "&waypoints=" + "%7C".join(f"{p[0]},{p[1]}" for p in list(paradas)[:9])
    return url


def dibujar_mapa(m, clave, alto=460):
    salida = st_folium(m, key=clave, height=alto, use_container_width=True,
                       returned_objects=["last_clicked"])
    clic = (salida or {}).get("last_clicked")
    if clic:
        punto = (round(clic["lat"], 5), round(clic["lng"], 5))
        # Solo cuenta como nuevo si es un clic distinto al último (así no pisa lo elegido en la lista)
        if st.session_state.get(f"{clave}_ultimo_clic") != punto:
            st.session_state[f"{clave}_ultimo_clic"] = punto
            fijar_punto(clave, punto, "El punto que marcaste en el mapa")
            st.rerun()


# ------------------------------------------------------------------ elegir ubicación fácil
def fijar_punto(clave, punto, nombre):
    st.session_state[f"{clave}_punto"] = punto
    st.session_state[f"{clave}_lugar"] = nombre
    st.session_state[f"{clave}_aviso"] = None


@st.cache_data(show_spinner=False, ttl=86400)
def buscar_cache(texto):
    return ags.buscar_direccion(texto)


def paso(n, texto, sub=""):
    st.markdown(f"""<div class="gr-step"><b>{n}</b><div><div class="gr-step-t">{texto}</div>
      <div class="gr-muted">{sub}</div></div></div>""", unsafe_allow_html=True)


def selector_ubicacion(clave, texto_busqueda):
    """Tres formas fáciles de elegir el lugar; el mapa se mueve solo. También se puede tocar el mapa."""
    def al_elegir_punto():
        sel = st.session_state.get(f"{clave}_sel")
        if sel:
            p = next(p for p in ags.PUNTOS if p["nombre"] == sel)
            fijar_punto(clave, p["coord"], p["nombre"])

    def al_buscar():
        txt = st.session_state.get(f"{clave}_dir", "").strip()
        if len(txt) < 3:
            return
        r = buscar_cache(txt)
        if r:
            fijar_punto(clave, (round(r[0], 5), round(r[1], 5)), r[2])
        else:
            st.session_state[f"{clave}_aviso"] = (f"No encontramos «{txt}». Prueba con el nombre de tu colonia "
                                                  "o una calle conocida, o toca el mapa.")

    c1, c2, c3 = st.columns([1.1, 1.3, .8], vertical_alignment="bottom")
    c1.selectbox("🚏 Elige un punto de encuentro", [p["nombre"] for p in ags.PUNTOS], index=None,
                 placeholder="Toca para ver la lista", key=f"{clave}_sel", on_change=al_elegir_punto)
    c2.text_input(f"🔎 {texto_busqueda}", placeholder="Ej. Pozo Bravo, Ojocaliente, Av. Convención",
                  key=f"{clave}_dir", on_change=al_buscar)
    if c3.button("📍 Usar mi ubicación", key=f"{clave}_gps_btn", use_container_width=True):
        st.session_state[f"{clave}_gps"] = True

    if st.session_state.get(f"{clave}_gps"):
        geo = get_geolocation(component_key=f"{clave}_geo")
        if geo and "coords" in geo:
            st.session_state[f"{clave}_gps"] = False
            fijar_punto(clave, (round(geo["coords"]["latitude"], 5), round(geo["coords"]["longitude"], 5)),
                        "Tu ubicación actual")
            st.rerun()
        elif geo and "error" in geo:
            st.session_state[f"{clave}_gps"] = False
            st.session_state[f"{clave}_aviso"] = ("No pudimos leer tu ubicación. Dale permiso de ubicación a tu "
                                                  "navegador, o elige el lugar de otra forma.")
        else:
            st.caption("📡 Buscando tu ubicación… si el navegador te pregunta, toca **Permitir**.")

    if st.session_state.get(f"{clave}_aviso"):
        st.warning(st.session_state[f"{clave}_aviso"])
    elif st.session_state.get(f"{clave}_lugar"):
        st.success(f"📍 **{st.session_state[f'{clave}_lugar']}** · ¿No es ahí? Toca el mapa para ajustarlo.")


def cuando(prefijo):
    c1, c2 = st.columns(2)
    hoy = dt.date.today().weekday()
    dia = c1.selectbox("Día", DIAS, index=hoy if hoy < 5 else 0, key=f"{prefijo}_dia")
    hora = c2.time_input("Hora de salida", dt.time(7, 30), step=900, key=f"{prefijo}_hora")
    return dia, hora


def bloque_tarifa(km, minutos, real, t, precio, tipo_gas, titulo="Tu cooperación"):
    origen_ruta = "ruta por calles" if real else "estimación (sin conexión a rutas)"
    st.markdown(f"""
    <div class="gr-card">
      <div class="gr-muted">{titulo}</div>
      <div class="gr-precio">${t['por_pasajero']}</div>
      <div class="gr-muted" style="margin:.3rem 0 .8rem;">MXN · {km:.1f} km · ~{minutos:.0f} min · {origen_ruta}</div>
      <div class="gr-fila"><span>⛽ {tipo_gas}</span><b>${precio:.2f}/L</b></div>
      <div class="gr-fila"><span>Gasolina del viaje ({t['litros']:.2f} L)</span><b>${t['gasolina']:.2f}</b></div>
      <div class="gr-fila"><span>Desgaste del auto ($0.90/km)</span><b>${t['desgaste']:.2f}</b></div>
      <div class="gr-fila"><span>Se divide entre</span><b>{t['ocupantes']} personas</b></div>
      <div class="gr-fila"><span>Servicio</span><b>$5.00</b></div>
      <div class="gr-fila"><span>Equivale a</span><b>${t['por_km']:.2f} por km</b></div>
    </div>
    """, unsafe_allow_html=True)


def prob_match(zona_origen, zona_destino, km, desvio, hora, dif, dia, asientos, coop, calif, previos):
    fila = pd.DataFrame([{
        "zona_origen": zona_origen, "zona_destino": zona_destino, "distancia_km": km,
        "desviacion_ruta_min": desvio, "hora_salida": hora, "diferencia_horaria_min": dif,
        "dia_semana": dia, "asientos_disponibles": asientos, "cooperacion_mxn": coop,
        "calificacion_conductor": calif, "viajes_previos_pasajero": previos}])
    return float(cargar_modelo().predict_proba(fila)[0][1])


def pin_marker(m, punto, emoji, color, tam, texto):
    folium.Marker(punto, tooltip=texto,
                  icon=folium.DivIcon(html=_pin(emoji, color, tam), icon_size=(tam, tam),
                                      icon_anchor=(tam // 2, tam // 2))).add_to(m)


# ------------------------------------------------------------------ pasajero
def vista_pasajero(precio, tipo_gas):
    campus = ags.CAMPUS_NOMBRE
    destino = ags.CAMPUS[campus]["coord"]

    paso(1, "¿Dónde te recogen?", "Elige la forma que se te haga más fácil, o toca el mapa.")
    selector_ubicacion("mapa_p", "O escribe tu colonia o calle")
    yo = st.session_state.get("mapa_p_punto")

    if not yo:
        dibujar_mapa(mapa_base(), "mapa_p")
        st.caption("🟣 Campus · 🔵 Puntos de encuentro seguros")
        return

    lugar = st.session_state.get("mapa_p_lugar") or "Tu ubicación"
    col_mapa, col_info = st.columns([1.6, 1], gap="large")
    with col_info:
        cercanos = [p for p in ags.puntos_cercanos(yo, 4) if p["dist"] > 0.05][:3]
        opciones = [f"📍 Aquí: {lugar}"] + [f"🚏 {p['nombre']} · {p['dist'] * 1000:.0f} m a pie" for p in cercanos]
        sel = st.radio("Confirma dónde te recogen", opciones, index=0,
                       help="Si prefieres, camina a un punto de encuentro seguro cercano.")
        i = opciones.index(sel)
        recogida = yo if i == 0 else cercanos[i - 1]["coord"]
        nombre_recogida = lugar if i == 0 else cercanos[i - 1]["nombre"]
        linea, km, minutos, real = ruta_cache(recogida, destino)
        t = ags.tarifa(km, precio, 14, pasajeros=1)
        bloque_tarifa(km, minutos, real, t, precio, tipo_gas)
        st.link_button("🗺️ Abrir ruta en Google Maps", link_google_maps(recogida, destino),
                       use_container_width=True)

    with col_mapa:
        m = mapa_base()
        pin_marker(m, yo, "🙋", "#ec4899", 34, f"Tú: {lugar}")
        folium.PolyLine(linea, color="#c6f432", weight=5, opacity=.9).add_to(m)
        if recogida != yo:
            folium.PolyLine([yo, recogida], color="#ec4899", weight=3, dash_array="6 8").add_to(m)
            pin_marker(m, recogida, "🚏", "#c6f432", 32, f"Te recogen en: {nombre_recogida}")
        m.fit_bounds([yo, destino], padding=(40, 40))
        dibujar_mapa(m, "mapa_p")
        st.caption("🟣 Campus · 🔵 Puntos de encuentro · 🟢 Ruta al campus")

    paso(2, "¿Cuándo vas?", f"🎓 {campus} · {ags.CAMPUS[campus]['direccion']}")
    dia, hora = cuando("p")

    paso(3, "Tus matches", "Conductores reales que pasan cerca de ti, ordenados por la IA.")
    hora_dec = a_decimal(hora)
    zona_o = ags.zona_de(recogida)
    zona_d = ags.CAMPUS[campus]["zona_destino"]
    correo = st.session_state.usuario["correo"]
    previos = db.contar_viajes(correo)
    tc = ags.tarifa(km, precio, 14, pasajeros=1)

    def guardar_solicitud():
        db.guardar_viaje(correo=correo, rol="pasajero", dia=dia, hora=a_hora(hora_dec),
                         ubicacion_lat=yo[0], ubicacion_lon=yo[1], recogida_nombre=nombre_recogida,
                         recogida_lat=recogida[0], recogida_lon=recogida[1], destino=campus,
                         km=round(km, 2), cooperacion=tc["por_pasajero"], detalle="Solicitud de ride")

    reales = []
    for _, c in db.conductores_disponibles(dia).iterrows():
        if c["correo"] == correo or not c["ruta"]:
            continue
        d = ags.distancia_a_ruta(recogida, [tuple(x) for x in json.loads(c["ruta"])])
        if d > 1.5:  # su ruta pasa a más de 1.5 km de donde te recogen
            continue
        h = int(c["hora"][:2]) + int(c["hora"][3:]) / 60
        desvio_min = d * 2 / 25 * 60  # ir y regresar a ~25 km/h
        asientos = int(c["asientos"] or 2)
        p = prob_match(zona_o, zona_d, km, desvio_min, h, abs(h - hora_dec) * 60, dia, asientos,
                       tc["por_pasajero"], 4.5, previos)
        reales.append((p, c, d, h, asientos))
    reales.sort(key=lambda x: -x[0])

    if reales:
        cols = st.columns(2)
        for i, (p, c, d, h, asientos) in enumerate(reales):
            with cols[i % 2]:
                tarjeta_conductor(c["nombre"], f"sale {c['hora']}",
                                  f"🚗 {asientos} lugar(es) · pasa a {d * 1000:.0f} m de tu punto",
                                  tc["por_pasajero"], p, '<span class="gr-badge gr-ok">✅ Real</span>')
                if st.button(f"🤝 Hacer match con {c['nombre'].split()[0]}", key=f"match_{c['correo']}",
                             use_container_width=True, type="primary" if i == 0 else "secondary"):
                    guardar_solicitud()
                    _, nuevo = db.crear_match(correo, c["correo"], "pasajero", recogida_nombre=nombre_recogida,
                                              recogida_lat=recogida[0], recogida_lon=recogida[1], dia=dia,
                                              hora=c["hora"], cooperacion=tc["por_pasajero"], prob=round(p, 3))
                    avisar("¡Match enviado! 🎉 Ve a la pestaña 💬 Matches para chatear." if nuevo
                           else "Ya tienes un match con esta persona. Búscalo en 💬 Matches.", globos=nuevo)
    else:
        st.info(f"Todavía no hay conductores reales que pasen cerca de ti el **{dia}**. "
                "Publica tu solicitud: los conductores la verán en su mapa y te podrán ofrecer ride.")

    if st.button("📣 Publicar mi solicitud para que los conductores me vean", use_container_width=True,
                 type="secondary" if reales else "primary", key="publicar_solicitud"):
        guardar_solicitud()
        st.toast(f"¡Listo! Los conductores que pasen por {nombre_recogida} te verán 🙌")

    with st.expander("👀 Ver ejemplos de cómo se ven los matches"):
        st.caption("Conductores de ejemplo (no son reales) para que veas cómo funciona la IA.")
        ej = []
        for c in ags.conductores_cerca(recogida, hora_dec):
            tce = ags.tarifa(km, precio, c["rendimiento"], pasajeros=1)
            p = prob_match(zona_o, zona_d, km, c["desvio_min"], c["hora"], abs(c["hora"] - hora_dec) * 60,
                           dia, c["asientos"], tce["por_pasajero"], c["calificacion"], previos)
            ej.append((p, c, tce))
        cols = st.columns(2)
        for i, (p, c, tce) in enumerate(sorted(ej, key=lambda x: -x[0])):
            with cols[i % 2]:
                tarjeta_conductor(c["nombre"], c["carrera"], f"⭐ {c['calificacion']} · {c['auto']} · "
                                  f"{c['asientos']} lugar(es) · sale {a_hora(c['hora'])}", tce["por_pasajero"], p,
                                  '<span class="gr-badge gr-meh">Ejemplo</span>')


def tarjeta_conductor(nombre, sub, detalle, precio, p, etiqueta=""):
    badge = ('<span class="gr-badge gr-ok">🔥 Match recomendado</span>' if p >= .5
             else '<span class="gr-badge gr-meh">Match poco probable</span>')
    st.markdown(f"""
    <div class="gr-card">
      <div class="gr-driver">
        <div class="gr-avatar">{nombre[:2].upper()}</div>
        <div style="flex:1">
          <b>{nombre}</b> · <span class="gr-muted">{sub}</span> {etiqueta}<br>
          <span class="gr-muted">{detalle}</span>
        </div>
        <div style="text-align:right"><b style="font-size:1.4rem">${precio}</b></div>
      </div>
      <div style="margin-top:.7rem;display:flex;justify-content:space-between;align-items:center">
        {badge}<span class="gr-muted">IA: {p * 100:.0f}% de match</span>
      </div>
      <div class="gr-bar"><i style="width:{p * 100:.0f}%"></i></div>
    </div>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ conductor
def vista_conductor(precio, tipo_gas):
    campus = ags.CAMPUS_NOMBRE
    destino = ags.CAMPUS[campus]["coord"]

    paso(1, "¿De dónde sales?", "Elige la forma que se te haga más fácil, o toca el mapa.")
    selector_ubicacion("mapa_c", "O escribe de dónde sales")
    salida = st.session_state.get("mapa_c_punto")
    if not salida:
        dibujar_mapa(mapa_base(), "mapa_c")
        st.caption("🟣 Campus · 🔵 Puntos de encuentro seguros")
        return

    paso(2, "¿Cuándo vas y cuántos lugares tienes?", f"🎓 {campus} · {ags.CAMPUS[campus]['direccion']}")
    dia, hora = cuando("c")
    c1, c2, c3 = st.columns(3)
    asientos = c1.slider("Lugares libres", 1, 4, 3)
    rendimiento = c2.slider("Rendimiento de tu auto (km/L)", 8, 22, 14)
    radio = c3.slider("Desvío máximo para recoger (km)", 0.3, 3.0, 1.0, 0.1)

    linea, km, minutos, real = ruta_cache(salida, destino)
    paradas = []
    for p in ags.PUNTOS:
        d = ags.distancia_a_ruta(p["coord"], linea)
        if d <= radio:
            paradas.append(dict(p, desvio=d, esperando=ags.pasajeros_esperando(p["nombre"])))
    paradas.sort(key=lambda p: -ags.distancia_km(p["coord"], destino))  # en el sentido del viaje
    reales = []
    for _, r in db.pasajeros_esperando(dia).iterrows():
        punto = (r["recogida_lat"], r["recogida_lon"])
        d = ags.distancia_a_ruta(punto, linea)
        if d <= radio:
            if r["correo"] != st.session_state.usuario["correo"]:
                reales.append({"correo": r["correo"], "nombre": r["nombre"], "lugar": r["recogida_nombre"],
                               "coord": punto, "hora": r["hora"], "desvio": d})
    reales = list({r["correo"]: r for r in reales}.values())  # una tarjeta por estudiante
    interesados = sum(len(p["esperando"]) for p in paradas) + len(reales)
    llevar = min(asientos, interesados)
    t = ags.tarifa(km, precio, rendimiento, pasajeros=max(1, llevar))

    paso(3, "Tu ruta y a quién puedes recoger", "🟢 Paradas sobre tu ruta · 🩷 Estudiantes que pidieron ride")
    col_mapa, col_info = st.columns([1.6, 1], gap="large")
    with col_info:
        bloque_tarifa(km, minutos, real, t, precio, tipo_gas, titulo="Cada pasajero te coopera")
        m1, m2 = st.columns(2)
        m1.metric("Recuperas", f"${t['por_pasajero'] * llevar}", f"{llevar} pasajero(s)")
        m2.metric("Gas del viaje", f"${t['gasolina']:.0f}")
        con_gente = [r["coord"] for r in reales] + [p["coord"] for p in paradas if p["esperando"]]
        st.link_button("🗺️ Navegar con Google Maps (con paradas)",
                       link_google_maps(salida, destino, con_gente), use_container_width=True)

    with col_mapa:
        m = mapa_base()
        folium.PolyLine(linea, color="#c6f432", weight=5, opacity=.9).add_to(m)
        folium.Circle(salida, radius=radio * 1000, color="#ec4899", fill=False, weight=1,
                      dash_array="4 6").add_to(m)
        pin_marker(m, salida, "🚘", "#ec4899", 34, f"Sales de: {st.session_state.get('mapa_c_lugar', 'aquí')}")
        for p in paradas:
            pin_marker(m, p["coord"], str(len(p["esperando"])), "#c6f432", 26,
                       f"🚏 {p['nombre']} · {len(p['esperando'])} esperando")
        for r in reales:
            pin_marker(m, r["coord"], "🙋", "#ec4899", 28, f"🙋 {r['nombre']} · {r['lugar']} · {r['hora']}")
        m.fit_bounds([salida, destino], padding=(40, 40))
        dibujar_mapa(m, "mapa_c")

    if reales:
        st.markdown("#### Estudiantes que pidieron ride sobre tu ruta 🙋")
        cols = st.columns(3)
        for i, r in enumerate(reales):
            with cols[i % 3]:
                st.markdown(f"""
                <div class="gr-card">
                  <span class="gr-badge gr-ok">Solicitud real · {dia} {r['hora']}</span>
                  <h4 style="margin-top:.5rem">{r['nombre']}</h4>
                  <div class="gr-muted">📍 {r['lugar']} · a {r['desvio'] * 1000:.0f} m de tu ruta</div>
                </div>""", unsafe_allow_html=True)
                if st.button(f"🤝 Ofrecer ride a {r['nombre'].split()[0]}", key=f"ofrecer_{r['correo']}",
                             use_container_width=True, type="primary"):
                    h = int(r["hora"][:2]) + int(r["hora"][3:]) / 60
                    p = prob_match(ags.zona_de(r["coord"]), ags.CAMPUS[campus]["zona_destino"], km,
                                   r["desvio"] * 2 / 25 * 60, a_decimal(hora), abs(h - a_decimal(hora)) * 60,
                                   dia, asientos, t["por_pasajero"], 4.5, 0)
                    _, nuevo = db.crear_match(r["correo"], st.session_state.usuario["correo"], "conductor",
                                              recogida_nombre=r["lugar"], recogida_lat=r["coord"][0],
                                              recogida_lon=r["coord"][1], dia=dia, hora=hora.strftime("%H:%M"),
                                              cooperacion=t["por_pasajero"], prob=round(p, 3))
                    avisar("¡Ride ofrecido! 🎉 Ve a 💬 Matches para chatear." if nuevo
                           else "Ya tienes un match con esta persona. Búscalo en 💬 Matches.", globos=nuevo)
    st.markdown("#### Dónde puedes pasar por ellos 🚏")
    if not paradas:
        st.info("No hay puntos de encuentro sobre tu ruta. Sube el desvío máximo para ver más opciones.")
    cols = st.columns(3)
    for i, p in enumerate(paradas):
        gente = ", ".join(f"{e['nombre']} ({e['carrera']})" for e in p["esperando"]) or "Nadie por ahora"
        with cols[i % 3]:
            st.markdown(f"""
            <div class="gr-card">
              <span class="gr-badge gr-pin">Parada {i + 1} · {p['zona']}</span>
              <h4 style="margin-top:.5rem">{p['nombre']}</h4>
              <div class="gr-muted">A {p['desvio'] * 1000:.0f} m de tu ruta</div>
              <div style="margin-top:.5rem">👥 {gente}</div>
            </div>""", unsafe_allow_html=True)
    st.caption("Publica tu ride para que los pasajeros de tu ruta te vean en sus matches.")
    if st.button("Publicar mi ride 🚀", type="primary", use_container_width=True):
        puntos = ([{"nombre": p["nombre"], "lat": p["coord"][0], "lon": p["coord"][1]} for p in paradas]
                  + [{"nombre": f"{r['nombre']} · {r['lugar']}", "lat": r["coord"][0], "lon": r["coord"][1]}
                     for r in reales])
        db.guardar_viaje(
            correo=st.session_state.usuario["correo"], rol="conductor", dia=dia,
            hora=hora.strftime("%H:%M"), ubicacion_lat=salida[0], ubicacion_lon=salida[1],
            paradas=puntos, destino=campus, km=round(km, 2), cooperacion=t["por_pasajero"],
            detalle=f"{asientos} lugar(es), rendimiento {rendimiento} km/L", asientos=asientos,
            ruta=json.dumps([[round(a, 5), round(b, 5)] for a, b in linea[::max(1, len(linea) // 150)] + [linea[-1]]]))
        st.toast("¡Ride publicado! Los pasajeros que estén en tu ruta te verán en sus matches 🙌")
        st.balloons()


# ------------------------------------------------------------------ app
def sigue_en_este_telefono():
    return db.dispositivo_activo(st.session_state.usuario["correo"]) == st.session_state.get("_disp")


def app():
    u = st.session_state.usuario
    if not sigue_en_este_telefono():
        disp = st.session_state.get("_disp")
        st.session_state.clear()
        st.session_state["_disp"] = disp
        st.session_state["_aviso"] = ("🔒 Tu cuenta se abrió en otro teléfono, por eso cerramos la sesión aquí.",
                                      False)
        st.rerun()
    mostrar_aviso()

    with st.sidebar:
        st.markdown("### ⛽ Precio de la gasolina")
        tipo_gas = st.radio("Tipo", list(ags.PRECIO_GAS_REF), label_visibility="collapsed")
        precio = st.number_input("Precio por litro (MXN)", 15.0, 40.0, ags.PRECIO_GAS_REF[tipo_gas], 0.01,
                                 help="Valor de referencia para Aguascalientes. Actualízalo con el precio de hoy.")
        st.caption("Referencia Ags: Magna $23.79 · Premium $25.94 (ene 2026). Cámbialo si subió o bajó.")
        st.divider()
        if st.button("Cerrar sesión", use_container_width=True):
            disp = st.session_state.get("_disp")
            db.liberar_dispositivo(u["correo"], disp)
            st.session_state.clear()
            st.session_state["_disp"] = disp
            st.rerun()
        st.caption("Al cerrar sesión podrás abrir tu cuenta en otro teléfono.")

    h1, h2 = st.columns([3, 1.3])
    with h1:
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:1rem">
          <div style="display:flex;align-items:center;gap:12px;"><svg width="48" height="48" viewBox="0 0 56 56"><rect width="56" height="56" rx="14" fill="#8B5CF6"/><path d="M8 40 C16 40, 20 30, 28 30 S40 22, 48 22" stroke="#2DD4BF" stroke-width="3" fill="none" stroke-linecap="round"/><circle cx="8" cy="40" r="3" fill="#2DD4BF"/><circle cx="48" cy="22" r="3" fill="#2DD4BF"/><path d="M16 28 L19 21 Q20 19 22 19 L34 19 Q36 19 37 21 L40 28 L40 34 L16 34 Z" fill="#FFFFFF"/><rect x="21" y="23" width="14" height="4" rx="1" fill="#8B5CF6"/><circle cx="21" cy="35" r="3" fill="#8B5CF6"/><circle cx="35" cy="35" r="3" fill="#8B5CF6"/></svg><span style="font-size:22px;font-weight:800;color:#FFFFFF;">GlobalRide</span></div>
          <span class="gr-badge gr-pin">⛽ {tipo_gas.split()[0]} ${precio:.2f}/L</span>
        </div>""", unsafe_allow_html=True)
    with h2:
        st.markdown(f"""
        <div class="gr-driver" style="justify-content:flex-end">
          <div style="text-align:right"><b>Hola, {u['nombre'].split()[0]} 👋</b><br>
          <span class="gr-muted">{u['matricula']} · {u['telefono'][:3]} {u['telefono'][3:6]} {u['telefono'][6:]}</span></div>
          <div class="gr-avatar">{iniciales(u['nombre'])}</div>
        </div>""", unsafe_allow_html=True)
    st.write("")

    mis_matches = db.matches_de(u["correo"])
    activos = int((mis_matches["estado"] != "rechazado").sum()) if len(mis_matches) else 0
    nombres = ["🙋 Busco ride", "🚘 Doy ride", f"💬 Matches ({activos})", "🧾 Mis viajes"]
    admin = es_admin(u["correo"])
    if admin:
        nombres.append("🛠️ Base de datos")
    pestanas = st.tabs(nombres, default=nombres[1] if u["rol"] == "conductor" else nombres[0])
    t_pas, t_con, t_match, t_mis = pestanas[:4]
    with t_match:
        vista_matches(u, mis_matches)
    with t_pas:
        vista_pasajero(precio, tipo_gas)
    with t_con:
        vista_conductor(precio, tipo_gas)
    with t_mis:
        mis = db.viajes_de(u["correo"])
        if len(mis):
            vista = mis.rename(columns={"creado": "Registrado", "rol": "Rol", "dia": "Día", "hora": "Hora",
                                        "recogida_nombre": "Recogida", "destino": "Destino", "km": "Km",
                                        "cooperacion": "Cooperación $", "detalle": "Detalle"})
            st.dataframe(vista[["Registrado", "Rol", "Día", "Hora", "Recogida", "Km", "Cooperación $", "Detalle"]],
                         use_container_width=True, hide_index=True)
        else:
            st.info("Aún no tienes viajes. ¡Pide o publica tu primer ride!")
        st.markdown(f"""
        <div class="gr-card"><h4>Tu perfil</h4>
          <div class="gr-fila"><span>Correo</span><b>{u['correo']}</b></div>
          <div class="gr-fila"><span>Matrícula</span><b>{u['matricula']}</b></div>
          <div class="gr-fila"><span>Teléfono</span><b>{u['telefono']}</b></div>
        </div>""", unsafe_allow_html=True)

    if admin:
        with pestanas[4]:
            panel_admin()

    st.caption("Modelo de match: regresión logística (F1 ≈ 0.80), entrenado con 1,000 viajes simulados. "
               "Los conductores con calificación y auto son de demostración; las solicitudes marcadas "
               "como «real» vienen de la base de datos. Rutas: OpenStreetMap / OSRM.")


# ------------------------------------------------------------------ matches y chat
ESTADOS = {"pendiente": "⏳ Pendiente", "aceptado": "✅ Aceptado", "rechazado": "❌ Rechazado"}


def vista_matches(u, df):
    yo = u["correo"]
    if not len(df):
        st.info("Aún no tienes matches. En **🙋 Busco ride** o **🚘 Doy ride** toca **🤝 Hacer match** "
                "u **Ofrecer ride** y aquí podrás chatear para ponerse de acuerdo.")
        return

    def otro(r):
        soy_pasajero = r["pasajero"] == yo
        return {"rol": "Conductor" if soy_pasajero else "Pasajero",
                "nombre": r["nombre_conductor"] if soy_pasajero else r["nombre_pasajero"],
                "tel": r["tel_conductor"] if soy_pasajero else r["tel_pasajero"],
                "emoji": "🚘" if soy_pasajero else "🙋"}

    etiquetas = {int(r["id"]): f"{otro(r)['emoji']} {otro(r)['nombre']} · {r['dia']} {r['hora']} · "
                               f"{ESTADOS.get(r['estado'], r['estado'])}" for _, r in df.iterrows()}
    mid = st.selectbox("Elige un match", list(etiquetas), format_func=etiquetas.get, key="match_sel")
    r = df[df["id"] == mid].iloc[0]
    o = otro(r)
    iniciaste = (r["iniciado_por"] == "pasajero") == (r["pasajero"] == yo)

    izq, der = st.columns([1, 1.3], gap="large")
    with izq:
        st.markdown(f"""
        <div class="gr-card">
          <div class="gr-driver">
            <div class="gr-avatar">{o['nombre'][:2].upper()}</div>
            <div style="flex:1"><b>{o['nombre']}</b><br><span class="gr-muted">{o['rol']}</span></div>
            <span class="gr-badge {'gr-ok' if r['estado'] == 'aceptado' else 'gr-meh'}">{ESTADOS[r['estado']]}</span>
          </div>
          <div style="margin-top:.8rem">
          <div class="gr-fila"><span>📍 Te recogen / recoges en</span><b>{r['recogida_nombre']}</b></div>
          <div class="gr-fila"><span>🗓️ Cuándo</span><b>{r['dia']} {r['hora']}</b></div>
          <div class="gr-fila"><span>💸 Cooperación</span><b>${r['cooperacion']:.0f}</b></div>
          <div class="gr-fila"><span>🤖 Match según la IA</span><b>{r['prob'] * 100:.0f}%</b></div>
          </div>
        </div>""", unsafe_allow_html=True)
        st.link_button("🗺️ Ver punto de recogida en Google Maps",
                       f"https://www.google.com/maps/search/?api=1&query={r['recogida_lat']},{r['recogida_lon']}",
                       use_container_width=True)

        if r["estado"] == "pendiente" and not iniciaste:
            st.markdown(f"**{o['nombre'].split()[0]}** quiere hacer match contigo:")
            a, b = st.columns(2)
            if a.button("✅ Aceptar", type="primary", use_container_width=True, key=f"acep_{mid}"):
                db.cambiar_estado(mid, "aceptado")
                db.enviar_mensaje(mid, yo, "✅ ¡Acepté el match! Nos vemos 🙌")
                st.rerun()
            if b.button("❌ Rechazar", use_container_width=True, key=f"rech_{mid}"):
                db.cambiar_estado(mid, "rechazado")
                st.rerun()
        elif r["estado"] == "pendiente":
            st.info(f"Esperando a que **{o['nombre'].split()[0]}** acepte. Mientras, pueden chatear 👉")
        elif r["estado"] == "aceptado":
            tel = str(o["tel"])
            texto = urllib.parse.quote(f"¡Hola {o['nombre'].split()[0]}! Soy {u['nombre'].split()[0]} de "
                                       f"GlobalRide 🚗, hicimos match para el {r['dia']} a las {r['hora']}.")
            st.markdown(f"📱 Teléfono de {o['nombre'].split()[0]}: **{tel[:3]} {tel[3:6]} {tel[6:]}**")
            a, b = st.columns(2)
            a.link_button("📞 Llamar", f"tel:+52{tel}", use_container_width=True)
            b.link_button("💬 WhatsApp", f"https://wa.me/52{tel}?text={texto}", use_container_width=True)
        else:
            st.warning("Este match fue rechazado. Busca otro en **🙋 Busco ride** o **🚘 Doy ride**.")
        if r["estado"] != "aceptado":
            st.caption("🔒 El teléfono se muestra cuando el match es aceptado.")

    with der:
        chat(mid, yo, o, activo=r["estado"] != "rechazado")


@st.fragment(run_every="5s")
def chat(mid, yo, o, activo=True):
    """Chat del match. Se actualiza solo cada 5 segundos."""
    if not sigue_en_este_telefono():
        st.rerun()
    st.markdown(f"#### 💬 Chat con {o['nombre'].split()[0]}")
    caja = st.container(height=360)  # se llena al final, ya con el mensaje nuevo guardado
    if activo:
        with st.form(f"form_chat_{mid}", clear_on_submit=True, border=False):
            c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
            msg = c1.text_input("Mensaje", placeholder="Escribe un mensaje…", label_visibility="collapsed")
            if c2.form_submit_button("Enviar ➤", use_container_width=True) and msg.strip():
                db.enviar_mensaje(mid, yo, msg.strip())
    msgs = db.mensajes_de(mid)
    with caja:
        if not len(msgs):
            st.caption("Escribe el primer mensaje para ponerse de acuerdo 👇 (hora, lugar, cooperación…)")
        for _, m in msgs.iterrows():
            mio = m["de"] == yo
            with st.chat_message("user" if mio else "assistant", avatar="🙂" if mio else o["emoji"]):
                st.markdown(f"{m['texto']}  \n<span class='gr-muted' style='font-size:.75rem'>"
                            f"{pd.to_datetime(m['creado']).strftime('%d/%m %H:%M')}</span>",
                            unsafe_allow_html=True)


# ------------------------------------------------------------------ admin
def es_admin(correo):
    """Correos con acceso al panel, definidos en los Secrets: ADMIN_EMAILS = ["a@...", "b@..."]."""
    try:
        return correo in [c.strip().lower() for c in st.secrets["ADMIN_EMAILS"]]
    except Exception:
        return False


def panel_admin():
    if not db.es_permanente():
        st.warning("La base de datos es un archivo local (SQLite). En Streamlit Cloud se borra cuando la app "
                   "se reinicia. Para que sea permanente, agrega DATABASE_URL en los Secrets.")
    us, vj = db.tabla("usuarios"), db.tabla("viajes")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Usuarios registrados", len(us))
    m2.metric("Viajes registrados", len(vj))
    m3.metric("Pasajeros", int((vj["rol"] == "pasajero").sum()) if len(vj) else 0)
    m4.metric("Conductores", int((vj["rol"] == "conductor").sum()) if len(vj) else 0)

    if len(vj):
        st.markdown("#### Mapa de ubicaciones registradas")
        m = mapa_base(alto_zoom=11)
        for _, r in vj.iterrows():
            if r["rol"] == "pasajero" and pd.notna(r["recogida_lat"]):
                folium.CircleMarker((r["recogida_lat"], r["recogida_lon"]), radius=7, color="#ec4899",
                                    fill=True, tooltip=f"🙋 Recogida: {r['recogida_nombre']} · {r['correo']}").add_to(m)
            elif r["rol"] == "conductor" and pd.notna(r["ubicacion_lat"]):
                folium.CircleMarker((r["ubicacion_lat"], r["ubicacion_lon"]), radius=7, color="#c6f432",
                                    fill=True, tooltip=f"🚘 Salida conductor · {r['correo']}").add_to(m)
                for pt in json.loads(r["paradas"] or "[]"):
                    folium.CircleMarker((pt["lat"], pt["lon"]), radius=4, color="#22d3ee", fill=True,
                                        tooltip=f"🚏 Puede recoger en: {pt['nombre']}").add_to(m)
        st_folium(m, key="mapa_admin", height=450, use_container_width=True, returned_objects=[])
        st.caption("🩷 Dónde recogen a pasajeros · 💚 De dónde salen conductores · 🩵 Dónde pueden recoger")

    st.markdown("#### Usuarios")
    st.dataframe(us, use_container_width=True, hide_index=True)
    st.download_button("Descargar usuarios (CSV)", us.to_csv(index=False).encode("utf-8"),
                       "usuarios_globalride.csv", "text/csv")
    mt = db.tabla("matches")
    st.markdown(f"#### Matches ({len(mt)}) · Mensajes ({len(db.tabla('mensajes'))})")
    st.dataframe(mt, use_container_width=True, hide_index=True)
    st.markdown("#### Viajes y ubicaciones")
    st.dataframe(vj, use_container_width=True, hide_index=True)
    st.download_button("Descargar viajes (CSV)", vj.to_csv(index=False).encode("utf-8"),
                       "viajes_globalride.csv", "text/csv")


if "usuario" not in st.session_state:
    pantalla_acceso()
else:
    app()
