"""
Proyecto de Probabilidad y Estadística
Analizador Probabilístico Bayesiano — Encuesta de Guitarra
Ejecutar: streamlit run app_guitarra.py
"""

import streamlit as st # Crea la interfaz web (botones, sliders, gráficas)
import pandas as pd # Lee el CSV y manipula los datos como una tabla
import numpy as np # Operaciones matemáticas (promedios, rangos, etc.)
import plotly.express as px # Gráficas interactivas fáciles (histogramas, barras)
import plotly.graph_objects as go # Gráficas más personalizadas (la curva posterior, etc.)
from sklearn.model_selection import train_test_split # Divide datos en entrenamiento/prueba
from sklearn.naive_bayes import GaussianNB # El clasificador Naive Bayes
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score
# ↑ Métricas para evaluar qué tan bien predice el modelo
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════
#  COLORES & CONFIGURACIÓN
# ══════════════════════════════════════════════════
st.set_page_config(page_title="Bayesian Guitar Analyzer", page_icon="🎸", layout="wide")

GOLD  = "#F0A500"
AMBER = "#C47D0E"
DARK  = "#0E0E12"
PANEL = "#16161E"
PAN2  = "#1E1E2A"
BRD   = "#2A2A3A"
TEXT  = "#E8E8F0"
MUTED = "#8888AA"
GRN   = "#4CAF78"
RED   = "#E05C5C"

# ── Estilos CSS globales ───────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Space+Grotesk:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {{ font-family:'Space Grotesk', sans-serif; }}
h1, h2, h3 {{ font-family:'Syne', sans-serif !important; }}
.stApp {{ background-color:{DARK}; color:{TEXT}; }}
section[data-testid="stSidebar"] {{ background-color:{PANEL} !important; border-right:1px solid {BRD}; }}
hr {{ border-color:{BRD} !important; margin:1.5rem 0; }}
::-webkit-scrollbar {{ width:6px; }}
::-webkit-scrollbar-thumb {{ background:{BRD}; border-radius:3px; }}

/* ── Hero banner ── */
.hero {{
    background: linear-gradient(135deg, {PAN2} 0%, #1a1428 50%, {PAN2} 100%);
    border:1px solid {BRD}; border-radius:16px;
    padding:2rem 2.5rem; margin-bottom:1.5rem;
    position:relative; overflow:hidden;
}}
.hero::before {{
    content:'🎸'; font-size:140px; position:absolute;
    right:-10px; top:-20px; opacity:.08; pointer-events:none;
}}
.hero h1 {{ color:{GOLD}; font-size:2.2rem; margin:0; letter-spacing:-0.5px; }}
.hero p  {{ color:{MUTED}; margin:.4rem 0 0; font-size:.95rem; }}

/* ── Tarjetas de métricas ── */
.metric-card {{
    background:{PAN2}; border:1px solid {BRD}; border-radius:12px;
    padding:1.1rem 1.3rem; text-align:center;
}}
.metric-card .label {{ color:{MUTED}; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }}
.metric-card .value {{ color:{GOLD}; font-size:2rem; font-family:'Syne',sans-serif; font-weight:700; }}
.metric-card .sub   {{ color:{TEXT}; font-size:.75rem; margin-top:.25rem; opacity:.7; }}

/* ── Encabezados de sección ── */
.sec {{
    border-left:4px solid {GOLD}; padding-left:.9rem; margin:2rem 0 .5rem;
}}
.sec h2 {{ color:{TEXT}; font-size:1.25rem; margin:0; }}
.sec p  {{ color:{MUTED}; font-size:.83rem; margin:.3rem 0 0; }}

/* ── Cajas de explicación ── */
.info {{
    background:{PAN2}; border:1px solid {BRD}; border-radius:10px;
    padding:.9rem 1.1rem; margin:.6rem 0 1rem;
    font-size:.84rem; color:{MUTED}; line-height:1.6;
}}
.info b {{ color:{TEXT}; }}

/* ── Fórmulas matemáticas ── */
.formula {{
    background:#12121A; border:1px solid {AMBER}; border-radius:8px;
    padding:.6rem 1.1rem; font-family:monospace;
    color:{GOLD}; font-size:.88rem; margin:.5rem 0;
}}

/* ── Caja de insight/conclusión ── */
.insight {{
    background:linear-gradient(90deg,#0d2217,{PAN2});
    border:1px solid {GRN}44; border-left:4px solid {GRN};
    border-radius:10px; padding:.9rem 1.1rem; color:{TEXT}; font-size:.87rem;
}}
</style>
""", unsafe_allow_html=True)

# ── Tema base para todas las gráficas Plotly ──────
PTPL = dict(
    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, family="Space Grotesk"),
    title_font=dict(color=TEXT, family="Syne"),
    xaxis=dict(gridcolor=BRD, zerolinecolor=BRD, tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor=BRD, zerolinecolor=BRD, tickfont=dict(color=MUTED)),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
    colorway=[GOLD, AMBER, GRN, RED, "#7B86FF"],
    margin=dict(t=50, b=40, l=40, r=20),
)

# ══════════════════════════════════════════════════
#  FUNCIONES DE APOYO
# ══════════════════════════════════════════════════

def mcard(label, value, sub="", color=GOLD):
    """Genera HTML de una tarjeta de métrica."""
    return f'<div class="metric-card"><div class="label">{label}</div><div class="value" style="color:{color}">{value}</div><div class="sub">{sub}</div></div>'

def short(col, n=70):
    """Acorta nombres para el sidebar y textos en prosa (trunca con …)."""
    txt = col.split(".")[-1].strip() if len(col) > 3 and col[1] == "." else col
    return txt[:n] + "…" if len(txt) > n else txt

def wrap(col, width=42):
    """Envuelve texto largo con saltos <br> para etiquetas en gráficas Plotly."""
    import textwrap
    txt = col.split(".")[-1].strip() if len(col) > 3 and col[1] == "." else col
    lines = textwrap.wrap(txt, width=width)
    return "<br>".join(lines) if lines else txt

def qcode(col):
    """Extrae el número de pregunta (ej. '2', '14') y devuelve 'P2', 'P14'.
    Para columnas sin número al inicio devuelve las primeras 3 letras."""
    import re
    m = re.match(r'(\d+)\.', col.strip())
    if m:
        return f"P{m.group(1)}"
    # fallback: first word abbreviated
    words = col.strip().split()
    return words[0][:4] if words else col[:4]

def make_ref_table(cols):
    """Crea un DataFrame con código → pregunta completa para mostrar debajo de la gráfica."""
    return pd.DataFrame({"Código": [qcode(c) for c in cols],
                         "Pregunta completa": [c for c in cols]})

def unique_map(cols, n=80):
    """Crea un diccionario {etiqueta_corta: nombre_real} con claves únicas."""
    seen, out = {}, {}
    for c in cols:
        k = short(c, n)
        if k in seen:
            seen[k] += 1; k = f"{k} [{seen[k]}]"
        else:
            seen[k] = 0
        out[k] = c
    return out

def detect_cols(df):
    """
    Clasifica cada columna del CSV:
      - Numérica  → int o float
      - Fecha     → texto que puede parsearse como fecha (1970-2100)
      - Binaria   → solo 2 valores distintos (Sí/No, 0/1...)
      - Categórica → todo lo demás
    """
    dates, nums, cats, bins = [], [], [], []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            nums.append(c)
        elif pd.api.types.is_datetime64_any_dtype(df[c]):
            dates.append(c)
        else:
            sample = df[c].dropna().head(5).astype(str)
            try:
                parsed = pd.to_datetime(sample, dayfirst=True, errors="raise")
                if parsed.dt.year.between(1970, 2100).all():
                    df[c] = pd.to_datetime(df[c], dayfirst=True, errors="coerce")
                    dates.append(c); continue
            except Exception:
                pass
            if df[c].dropna().nunique() == 2:
                bins.append(c)
            else:
                cats.append(c)
    return df, dates, nums, cats, bins

# ══════════════════════════════════════════════════
#  HERO HEADER
# ══════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <h1>🎸 Analizador Probabilístico Bayesiano</h1>
  <p>Proyecto de Probabilidad y Estadística · Encuesta sobre Guitarra: Precisión y Repertorio</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════
#  I. CARGAR ARCHIVO CSV
# ══════════════════════════════════════════════════
st.markdown('<div class="sec"><h2>📂 I. Cargar archivo CSV</h2><p>Sube el archivo de respuestas para iniciar el análisis.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="info">El sistema leerá el CSV y detectará automáticamente qué tipo de dato tiene cada columna: <b>fecha</b>, <b>número</b>, <b>binaria</b> (Sí/No) o <b>texto/categoría</b>.</div>', unsafe_allow_html=True)

uploaded = st.file_uploader("Arrastra o selecciona tu CSV", type=["csv"], label_visibility="collapsed")
if not uploaded:
    st.info("⬆️  Sube el CSV de la encuesta para iniciar el análisis.")
    st.stop()

df_raw = pd.read_csv(uploaded)

# ══════════════════════════════════════════════════
#  II. DETECCIÓN AUTOMÁTICA DE COLUMNAS
# ══════════════════════════════════════════════════
st.markdown("---")
st.markdown('<div class="sec"><h2>🔍 II. Detección automática de columnas</h2><p>Clasifica cada columna del CSV por su tipo de dato.</p></div>', unsafe_allow_html=True)

df, date_cols, num_cols, cat_cols, bin_cols = detect_cols(df_raw.copy())

# Recortar outliers extremos en columnas numéricas (ej. errores de captura)
for c in num_cols:
    df[c] = df[c].clip(df[c].quantile(0.01), df[c].quantile(0.99))

# ── Tarjetas resumen ──────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
for col, lbl, sub in [
    (c1, len(df),        "Respuestas totales"),
    (c2, len(date_cols), "🗓 Fechas"),
    (c3, len(num_cols),  "🔢 Numéricas"),
    (c4, len(cat_cols),  "🔤 Categóricas"),
    (c5, len(bin_cols),  "⚡ Binarias"),
]:
    col.markdown(mcard(sub, str(lbl), "columnas detectadas"), unsafe_allow_html=True)

# ── Vista previa expandible ───────────────────────
with st.expander("📋 Ver vista previa de los datos y columnas detectadas"):
    st.write("##### Primeras 5 filas del CSV")
    st.dataframe(df.head(5), use_container_width=True)

    tipo_map = (
        [(c, "🗓 Fecha")      for c in date_cols] +
        [(c, "🔢 Numérica")   for c in num_cols]  +
        [(c, "🔤 Categórica") for c in cat_cols]  +
        [(c, "⚡ Binaria")    for c in bin_cols]
    )
    st.write("##### Tipos de columna detectados")
    st.dataframe(
        pd.DataFrame(tipo_map, columns=["Columna", "Tipo detectado"]),
        use_container_width=True, hide_index=True
    )

# ══════════════════════════════════════════════════
#  SIDEBAR — CONFIGURACIÓN INTERACTIVA
# ══════════════════════════════════════════════════
all_cats = cat_cols + bin_cols
if not all_cats or not num_cols:
    st.error("❌ Se necesita al menos una columna categórica/binaria y una numérica.")
    st.stop()

with st.sidebar:
    st.markdown(f"<h2 style='color:{GOLD};font-family:Syne'>⚙️ Configuración</h2>", unsafe_allow_html=True)
    st.caption("Ajusta las variables para el análisis bayesiano.")

    # ── Variable objetivo (el "evento" a predecir) ──
    st.markdown("---")
    st.markdown(f"<span style='color:{MUTED};font-size:.8rem'>VARIABLE OBJETIVO</span>", unsafe_allow_html=True)
    mcat       = unique_map(all_cats)
    target_col = mcat[st.selectbox("Columna objetivo (evento)", list(mcat.keys()))]
    vals       = sorted(df[target_col].dropna().unique().tolist(), key=str)
    val_fallo  = st.selectbox("Valor que representa el 'Evento/Fallo'", vals)

    # ── Variable de evidencia (la que usamos para predecir) ──
    st.markdown("---")
    st.markdown(f"<span style='color:{MUTED};font-size:.8rem'>VARIABLE DE EVIDENCIA</span>", unsafe_allow_html=True)
    mnum     = unique_map(num_cols)
    evid_col = mnum[st.selectbox("Columna de evidencia (numérica)", list(mnum.keys()))]

    emin = float(df[evid_col].min())
    emax = float(df[evid_col].max())
    if emin == emax: emax = emin + 1.0
    step = max((emax - emin) / 20, 0.01)
    umbral = st.slider("Umbral de corte", emin, emax,
                       float(np.clip(df[evid_col].median(), emin, emax)), step)

    # ── Parámetros del clasificador ──
    st.markdown("---")
    st.markdown(f"<span style='color:{MUTED};font-size:.8rem'>NAIVE BAYES</span>", unsafe_allow_html=True)
    test_pct  = st.slider("Proporción de prueba (%)", 10, 40, 30) / 100
    rand_seed = st.number_input("Semilla aleatoria", value=42, step=1)

# ══════════════════════════════════════════════════
#  III. VARIABLE OBJETIVO — resumen rápido
# ══════════════════════════════════════════════════
st.markdown("---")
st.markdown('<div class="sec"><h2>🎯 III. Variable objetivo identificada</h2><p>El evento que el sistema intentará predecir con el modelo bayesiano.</p></div>', unsafe_allow_html=True)
freq_obj = df[target_col].value_counts(normalize=True)
st.markdown(f'<div class="info"><b>Variable objetivo:</b> {short(target_col)} &nbsp;·&nbsp; <b>Evento/Fallo:</b> "{str(val_fallo)[:40]}" &nbsp;·&nbsp; Aparece en el <b>{freq_obj.get(val_fallo, 0):.1%}</b> de las respuestas.</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════
#  IV. PROBABILIDADES + TEOREMA DE BAYES
# ══════════════════════════════════════════════════
st.markdown("---")
st.markdown('<div class="sec"><h2>🧮 IV. Cálculo de Probabilidades — Teorema de Bayes</h2><p>P(A), P(B|A), P(A|B) y la actualización bayesiana.</p></div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="info">
  <b>Evento A</b> = la respuesta es "{str(val_fallo)[:40]}" en la variable objetivo.<br>
  <b>Evento B</b> = la variable de evidencia supera el umbral elegido.<br><br>
  · <b>P(A)</b> — probabilidad base de que ocurra el evento (sin ninguna información extra).<br>
  · <b>P(B|A)</b> — verosimilitud: de quienes tuvieron el evento, ¿cuántos superaron el umbral?<br>
  · <b>P(A|B)</b> — probabilidad posterior: sabiendo que se superó el umbral, ¿qué tan probable es el evento?
</div>
<div class="formula">P(A | B) = [ P(B | A) · P(A) ] / P(B)</div>
""", unsafe_allow_html=True)

# ── Cálculo de probabilidades ─────────────────────
dc        = df[[target_col, evid_col]].dropna()
A         = dc[target_col] == val_fallo
p_a       = A.mean()
p_b       = (dc[evid_col] > umbral).mean()
p_b_giv_a = dc.loc[A, evid_col].gt(umbral).mean() if A.sum() > 0 else 0.0
p_a_giv_b = (p_b_giv_a * p_a) / p_b if p_b > 0 else 0.0
lift      = p_a_giv_b / p_a if p_a > 0 else 1.0

# ── Tarjetas de resultado ─────────────────────────
g1, g2, g3, g4 = st.columns(4)
g1.markdown(mcard("P(A) — Probabilidad Base",      f"{p_a:.1%}",      f"Evento: {str(val_fallo)[:28]}"),           unsafe_allow_html=True)
g2.markdown(mcard("P(B) — Probabilidad Evidencia", f"{p_b:.1%}",      f"Evidencia &gt; {umbral:.1f}"),             unsafe_allow_html=True)
g3.markdown(mcard("P(B|A) — Verosimilitud",        f"{p_b_giv_a:.1%}", "Evidencia dado que ocurrió el evento"),    unsafe_allow_html=True)
g4.markdown(mcard("P(A|B) — Probabilidad Posterior", f"{p_a_giv_b:.1%}", f"Lift: {lift:.2f}× vs. base",
            GRN if lift >= 1 else RED), unsafe_allow_html=True)

# ══════════════════════════════════════════════════
#  V. VISUALIZACIONES OBLIGATORIAS
# ══════════════════════════════════════════════════

# ── V.1 Comparación P(A) vs P(A|B) ───────────────
st.markdown("---")
st.markdown('<div class="sec"><h2>📊 V.1 Comparación P(Fallo) vs P(Fallo | Evidencia)</h2><p>¿Cuánto cambia la probabilidad al agregar la evidencia?</p></div>', unsafe_allow_html=True)
st.markdown('<div class="info">La barra izquierda es la probabilidad <b>sin información extra</b>. La barra derecha es la probabilidad <b>actualizada</b> usando el Teorema de Bayes. Si la derecha es más alta, la evidencia es un buen predictor del evento.</div>', unsafe_allow_html=True)

d_pct = (p_a_giv_b - p_a) / p_a * 100 if p_a > 0 else 0

fig_cmp = go.Figure(go.Bar(
    x=["P(A) — Sin evidencia", "P(A|B) — Con evidencia"],
    y=[p_a, p_a_giv_b],
    marker_color=[AMBER, GOLD if lift >= 1 else RED],
    text=[f"{p_a:.1%}", f"{p_a_giv_b:.1%}"],
    textposition="outside", textfont=dict(color=TEXT, size=14, family="Syne"), width=0.45,
))
fig_cmp.add_shape(type="line", x0=-0.5, x1=1.5, y0=p_a, y1=p_a,
                  line=dict(color=MUTED, dash="dot", width=1.5))
fig_cmp.update_layout(**PTPL, title="Actualización Bayesiana: probabilidad antes y después de la evidencia",
                       yaxis_tickformat=".0%", showlegend=False, height=350)
st.plotly_chart(fig_cmp, use_container_width=True)

st.markdown(f'<div class="insight">💡 <b>Insight Bayesiano:</b> La probabilidad del evento <em>"{str(val_fallo)[:50]}"</em> <b>{"aumenta" if d_pct>=0 else "disminuye"} un {abs(d_pct):.1f}%</b> cuando la variable <em>"{short(evid_col)}"</em> supera el umbral de <b>{umbral:.1f}</b>. {"→ La evidencia es un predictor relevante." if abs(d_pct) > 10 else "→ La evidencia tiene poca influencia; prueba otro umbral o variable."}</div>', unsafe_allow_html=True)

# ── V.2 Histogramas de variables numéricas ────────
st.markdown("---")
st.markdown('<div class="sec"><h2>📈 V.2 Histogramas de Variables Numéricas</h2><p>Distribución de cada variable cuantitativa, separada por grupo del evento.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="info">Cada barra muestra cuántas personas dieron un valor dentro de ese rango. Si las barras del <b>evento (dorado)</b> y del <b>no-evento</b> se ubican en rangos distintos, esa variable ayuda a predecir el evento. Si se traslapan mucho, no discrimina bien entre grupos.</div>', unsafe_allow_html=True)

cols_h = st.multiselect("Selecciona columnas a graficar", num_cols, default=num_cols[:min(4, len(num_cols))])
for i in range(0, len(cols_h), 2):
    pair = cols_h[i:i+2]
    hcols = st.columns(len(pair))
    for cn, hc in zip(pair, hcols):
        fig_h = px.histogram(
            df[[cn, target_col]].dropna(), x=cn, color=target_col, nbins=20,
            color_discrete_sequence=[GOLD, AMBER, GRN, RED, "#7B86FF"],
            opacity=0.75, title=wrap(cn, 55),
            labels={cn: wrap(cn, 45), target_col: "Evento"},
        )
        fig_h.update_layout(**PTPL, height=360,
                              title=dict(font=dict(size=13)))
        hc.plotly_chart(fig_h, use_container_width=True)

# ── V.3 Gráfica temporal (si hay columna de fecha) ─
if date_cols:
    st.markdown("---")
    st.markdown('<div class="sec"><h2>🕐 V.3 Tendencia Temporal</h2><p>Evolución de la variable de evidencia según la fecha de respuesta.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="info">Cada punto es una respuesta ubicada en el tiempo. La <b>línea punteada dorada</b> es la tendencia lineal: si sube, quienes respondieron después tienen valores más altos en esa variable. La <b>línea horizontal gris</b> marca el umbral actual.</div>', unsafe_allow_html=True)

    tmp_t = df[[date_cols[0], evid_col, target_col]].dropna().sort_values(date_cols[0])
    ts    = tmp_t[date_cols[0]].astype(np.int64)
    trend = np.polyval(np.polyfit(ts, tmp_t[evid_col].astype(float), 1), ts)

    fig_t = px.scatter(tmp_t, x=date_cols[0], y=evid_col, color=target_col,
                       color_discrete_sequence=[GOLD, RED, GRN, AMBER],
                       title=f"Evolución de '{wrap(evid_col, 55)}' en el tiempo",
                       labels={date_cols[0]: "Fecha de respuesta", evid_col: wrap(evid_col, 45)})
    fig_t.add_trace(go.Scatter(x=tmp_t[date_cols[0]], y=trend, mode="lines",
                               line=dict(color=GOLD, width=2, dash="dot"),
                               name="Tendencia lineal", showlegend=True))
    fig_t.add_hline(y=umbral, line_dash="dot", line_color=MUTED,
                    annotation_text=f"Umbral: {umbral:.1f}", annotation_font_color=MUTED)
    fig_t.update_layout(**PTPL, height=380)
    st.plotly_chart(fig_t, use_container_width=True)

# ── V.4 Curva de probabilidad posterior ───────────
st.markdown("---")
st.markdown('<div class="sec"><h2>📉 V.4 Curva de Probabilidad Posterior</h2><p>Cómo cambia P(A|B) conforme el umbral varía de mínimo a máximo.</p></div>', unsafe_allow_html=True)
st.markdown(f'<div class="info">Cada punto de la curva responde: <em>"Si pongo el umbral aquí, ¿cuánto cambia la probabilidad del evento?"</em> Si la curva está <b>por encima de la línea gris</b> (P(A) base), la evidencia incrementa la probabilidad. La <b>línea vertical punteada</b> es el umbral seleccionado.</div>', unsafe_allow_html=True)

thresholds = np.linspace(emin, emax, 60)
posteriors = []
for thr in thresholds:
    _pb  = (dc[evid_col] > thr).mean()
    _pba = dc.loc[A, evid_col].gt(thr).mean() if A.sum() > 0 else 0
    posteriors.append((_pba * p_a) / _pb if _pb > 0 else 0)

fig_post = go.Figure()
fig_post.add_trace(go.Scatter(
    x=thresholds, y=posteriors, mode="lines",
    line=dict(color=GOLD, width=2.5),
    fill="tozeroy", fillcolor="rgba(196,125,14,0.12)",
    name="P(A|B) posterior",
))
fig_post.add_vline(x=umbral, line_dash="dot", line_color=TEXT,
                   annotation_text=f"Umbral actual: {umbral:.1f}", annotation_font_color=GOLD)
fig_post.add_hline(y=p_a, line_dash="dash", line_color=MUTED,
                   annotation_text=f"P(A) base: {p_a:.1%}", annotation_font_color=MUTED)
fig_post.update_layout(**PTPL, title="P(A | Evidencia > umbral) vs. Umbral",
                        xaxis_title=wrap(evid_col, 50), yaxis_title="Probabilidad Posterior P(A|B)",
                        yaxis_tickformat=".0%", height=380)
st.plotly_chart(fig_post, use_container_width=True)

# ── Distribución de variables categóricas (bonus visual) ──
st.markdown("---")
st.markdown('<div class="sec"><h2>🗂 Variables Categóricas</h2><p>Frecuencia de cada respuesta en las preguntas de opción múltiple.</p></div>', unsafe_allow_html=True)
st.markdown('<div class="info">Cada barra muestra cuántas personas eligieron esa opción. Útil para ver cuáles son las respuestas más comunes en la encuesta.</div>', unsafe_allow_html=True)

short_cats = [c for c in cat_cols if df[c].nunique() <= 10][:6]
if short_cats:
    for i in range(0, len(short_cats), 2):
        pair = short_cats[i:i+2]
        cc = st.columns(len(pair))
        for cn, cont in zip(pair, cc):
            vc = df[cn].value_counts().reset_index()
            vc.columns = ["Valor", "Conteo"]
            fig_c = px.bar(vc, y="Valor", x="Conteo", orientation="h",
                           color="Conteo", color_continuous_scale=[[0, PAN2], [1, GOLD]],
                           title=wrap(cn, 55), text="Conteo")
            fig_c.update_coloraxes(showscale=False)
            fig_c.update_layout(**PTPL, height=320)
            fig_c.update_yaxes(categoryorder="total ascending", tickfont=dict(size=11, color=MUTED))
            cont.plotly_chart(fig_c, use_container_width=True)

# ══════════════════════════════════════════════════
#  VI. CLASIFICADOR NAIVE BAYES
# ══════════════════════════════════════════════════
st.markdown("---")
st.markdown('<div class="sec"><h2>🤖 VI. Clasificador Naive Bayes</h2><p>Predice el evento usando todas las variables numéricas al mismo tiempo.</p></div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="info">
  <b>¿Cómo funciona?</b> Aplica el Teorema de Bayes con varias variables a la vez. Asume que
  cada variable actúa de forma independiente (por eso se llama "ingenuo"). Aprende con el
  <b>{int((1-test_pct)*100)}%</b> de los datos y se evalúa con el <b>{int(test_pct*100)}%</b> restante.
</div>
<div class="formula">P(A | x₁, x₂, …, xₙ) ∝ P(A) · P(x₁|A) · P(x₂|A) · … · P(xₙ|A)</div>
""", unsafe_allow_html=True)

X = df[num_cols].dropna()
y = df.loc[X.index, target_col].astype(str)
y = y[y.notna()]; X = X.loc[y.index]

if len(X) < 10:
    st.warning("⚠️ Datos insuficientes para entrenar el modelo.")
else:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_pct, random_state=int(rand_seed))
    model = GaussianNB()
    model.fit(Xtr, ytr)
    yp = model.predict(Xte)

    labels = sorted(y.unique())
    cm     = confusion_matrix(yte, yp, labels=labels)
    acc    = accuracy_score(yte, yp)
    pos    = str(val_fallo)

    if len(labels) == 2 and pos in labels:
        sens = recall_score(yte, yp, pos_label=pos, average="binary", zero_division=0)
        neg  = yte != pos
        spec = float((yp[neg] != pos).mean()) if neg.sum() > 0 else float("nan")
        prec = precision_score(yte, yp, pos_label=pos, average="binary", zero_division=0)
    else:
        sens = recall_score(yte, yp, average="macro", zero_division=0)
        spec = float("nan")
        prec = precision_score(yte, yp, average="macro", zero_division=0)

    # ── Tarjetas de métricas del modelo ───────────
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(mcard("Accuracy",      f"{acc:.1%}",  "Acierto global del modelo"), unsafe_allow_html=True)
    m2.markdown(mcard("Sensibilidad",  f"{sens:.1%}" if not np.isnan(sens) else "N/A",
                      "Detecta eventos reales", GRN if not np.isnan(sens) and sens > .6 else RED), unsafe_allow_html=True)
    m3.markdown(mcard("Especificidad", f"{spec:.1%}" if not np.isnan(spec) else "Multiclase",
                      "Rechaza correctamente no-eventos", GRN if not np.isnan(spec) and spec > .6 else AMBER), unsafe_allow_html=True)
    m4.markdown(mcard("Precisión",     f"{prec:.1%}", "Positivos predichos que son reales"), unsafe_allow_html=True)

    st.markdown('<div class="info" style="margin-top:.8rem"><b>Accuracy:</b> % total de aciertos. <b>Sensibilidad:</b> de todos los eventos reales, cuántos detectó el modelo (evita falsos negativos). <b>Especificidad:</b> de todos los no-eventos, cuántos clasificó bien (evita falsos positivos). <b>Precisión:</b> de lo que predijo como evento, qué fracción realmente lo era.</div>', unsafe_allow_html=True)

    # ── V.5 Matriz de confusión ───────────────────
    st.markdown('<div class="sec" style="margin-top:1.5rem"><h2>🔲 V.5 Matriz de Confusión</h2><p>Predicciones del modelo comparadas contra los valores reales.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="info"><b>Filas</b> = clase real · <b>Columnas</b> = clase predicha. La <b>diagonal dorada</b> son los aciertos. Fuera de ella son errores: <em>Falso Positivo</em> = predijo evento pero no lo era; <em>Falso Negativo</em> = predijo no-evento pero sí lo era. Un buen modelo tiene la diagonal brillante y ceros fuera.</div>', unsafe_allow_html=True)

    import textwrap as _tw
    fig_cm = px.imshow(cm,
                       labels=dict(x="Predicho", y="Real", color="Conteo"),
                       x=["<br>".join(_tw.wrap(str(l), 22)) for l in labels],
                       y=["<br>".join(_tw.wrap(str(l), 22)) for l in labels],
                       color_continuous_scale=[[0, PAN2], [0.4, AMBER], [1, GOLD]],
                       text_auto=True, title="Matriz de Confusión — Naive Bayes")
    fig_cm.update_layout(**PTPL, height=420, coloraxis_showscale=False)
    fig_cm.update_traces(textfont=dict(size=16, color=DARK, family="Syne"))
    st.plotly_chart(fig_cm, use_container_width=True)

    # ── Correlación entre variables numéricas ─────
    if len(num_cols) >= 2:
        st.markdown('<div class="sec"><h2>🔗 Correlación entre Variables Numéricas</h2><p>Qué tan relacionadas están las variables entre sí.</p></div>', unsafe_allow_html=True)
        st.markdown('<div class="info">Valor de <b>r</b> va de −1 a +1. <b>Dorado (r ≈ +1)</b>: cuando una sube, la otra también. <b>Rojo (r ≈ −1)</b>: relación inversa. <b>r ≈ 0</b>: sin relación. En Naive Bayes se asume que las variables son independientes; si hay r &gt; 0.8 entre dos, el modelo puede sobreestimar su importancia.<br>Los ejes usan el código de pregunta (P2, P11…). La tabla de referencia está debajo de la gráfica.</div>', unsafe_allow_html=True)

        corr = df[num_cols].corr()
        codes_corr = [qcode(c) for c in num_cols]
        fig_corr = px.imshow(corr, x=codes_corr, y=codes_corr,
                             labels=dict(color="r"),
                             color_continuous_scale=[[0, RED], [0.5, PAN2], [1, GOLD]],
                             zmin=-1, zmax=1, text_auto=".2f", title="Matriz de Correlación de Pearson")
        fig_corr.update_layout(**PTPL, height=420)
        fig_corr.update_traces(textfont=dict(size=13, color=TEXT))
        st.plotly_chart(fig_corr, use_container_width=True)
        with st.expander("📋 Referencia de códigos de pregunta (correlación)"):
            st.dataframe(make_ref_table(num_cols), use_container_width=True, hide_index=True)

    # ── Tamaño de efecto por variable ─────────────
    st.markdown('<div class="sec"><h2>📌 Influencia de Cada Variable en el Modelo</h2><p>Qué variable diferencia más al grupo del evento vs. el resto.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="info"><b>Barra dorada</b> = el grupo del evento tiene valores más altos en esa variable. <b>Barra roja</b> = valores más bajos. <b>Barras largas</b> = la variable es muy útil para distinguir grupos y el modelo la aprovecha más.</div>', unsafe_allow_html=True)

    ev_mask = y == pos
    eff = ((X[ev_mask].mean() - X[~ev_mask].mean()) / X.std().replace(0, 1)).sort_values()
    codes_eff = [qcode(c) for c in eff.index]
    fig_eff = go.Figure(go.Bar(
        x=eff.values, y=codes_eff, orientation="h",
        marker_color=[GOLD if v > 0 else RED for v in eff.values],
        text=[f"{v:+.2f}" for v in eff.values], textposition="outside",
        textfont=dict(color=TEXT, size=12),
    ))
    fig_eff.add_vline(x=0, line_color=MUTED, line_dash="dot")
    fig_eff.update_layout(**PTPL, xaxis_title="Diferencia normalizada (evento − no evento)",
                           title="Tamaño de Efecto por Variable (d de Cohen aprox.)",
                           height=max(300, len(eff) * 55))
    fig_eff.update_yaxes(tickfont=dict(size=13, color=TEXT), gridcolor=BRD)
    st.plotly_chart(fig_eff, use_container_width=True)
    with st.expander("📋 Referencia de códigos de pregunta (influencia de variables)"):
        st.dataframe(make_ref_table(list(eff.index)), use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════
    #  VII. INSIGHTS ESTADÍSTICOS
    # ══════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<div class="sec"><h2>🔬 VII. Insights Estadísticos</h2><p>Resumen automático de los hallazgos más importantes del análisis.</p></div>', unsafe_allow_html=True)

    top_var  = eff.abs().idxmax()
    freq_val = df[target_col].value_counts().idxmax()
    freq_pct = df[target_col].value_counts(normalize=True).max()

    st.markdown(f"""
    <div class="insight">
      📌 <b>Distribución del evento:</b> La respuesta más frecuente en
      <em>"{short(target_col)}"</em> es <b>"{str(freq_val)[:40]}"</b>
      ({freq_pct:.1%} de los encuestados).<br><br>
      📌 <b>Actualización Bayesiana:</b> Al incorporar la evidencia
      <em>"{short(evid_col)}"</em> con umbral {umbral:.1f},
      la probabilidad del evento <b>{"aumenta" if d_pct>=0 else "disminuye"} un {abs(d_pct):.1f}%</b>
      (de {p_a:.1%} → {p_a_giv_b:.1%}).<br><br>
      📌 <b>Variable más discriminante:</b> <em>"{short(top_var)}"</em>
      (d = {eff.abs().max():.2f}) es la que mejor separa los grupos en el clasificador.<br><br>
      📌 <b>Rendimiento del modelo:</b> Naive Bayes alcanza <b>accuracy {acc:.1%}</b>
      con {len(Xte)} muestras de prueba.
      {"✅ Buen resultado para el tamaño de la encuesta." if acc > 0.5 else
       "⚠️ El modelo tiene dificultades — prueba cambiar la variable objetivo o el umbral."}
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────
st.markdown("---")
st.markdown(f'<div style="text-align:center;color:{MUTED};font-size:.78rem;padding:1rem 0 2rem">🎸 Proyecto de Probabilidad y Estadística &nbsp;·&nbsp; Encuesta sobre Guitarra: Precisión y Repertorio &nbsp;·&nbsp; Análisis Bayesiano con Naive Bayes</div>', unsafe_allow_html=True)