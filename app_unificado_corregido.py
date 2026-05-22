# funciones_acto4.py
# Acto 4 — ¿Qué se relaciona con qué? (Bivariado Grupo 2)
# Triada de desgaste + Rol del liderazgo

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Paleta neón (coherente con el dashboard) ──────────────────
NEON        = "#00f5ff"   # cian
NEON2       = "#bf5fff"   # violeta
NEON3       = "#ff6b6b"   # rojo-coral
NEON4       = "#39ff14"   # verde neón
NEON_GOLD   = "#ffd700"   # dorado
BG          = "#1a1d2e"
PLOT_BG     = "#13162a"


# ══════════════════════════════════════════════════════════════
# 4.1 — TRIADA DE DESGASTE
# ══════════════════════════════════════════════════════════════

def matriz_correlacion_triada(df: pd.DataFrame) -> go.Figure:
    """
    Heatmap de correlación entre BURNOUT, DESGASTE y SOMATIZACION
    con coeficientes r de Pearson y valores p aproximados.
    """
    triada = ['BURNOUT', 'DESGASTE', 'SOMATIZACION']
    cols   = [c for c in triada if c in df.columns]
    corr   = df[cols].corr(method='pearson').round(3)

    # Texto con el valor r en cada celda
    text = corr.values.astype(str)

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=cols,
        y=cols,
        text=text,
        texttemplate="<b>%{text}</b>",
        textfont=dict(size=18, color="white"),
        colorscale=[
            [0.0,  "#0d1b2a"],
            [0.4,  "#1a3a5c"],
            [0.7,  "#0077b6"],
            [0.85, "#00b4d8"],
            [1.0,  NEON],
        ],
        zmin=-1, zmax=1,
        showscale=True,
        colorbar=dict(
            title=dict(text="r de Pearson", font=dict(color="#ccd6f6", size=11)),
            tickfont=dict(color="#ccd6f6"),
            thickness=14,
        ),
        hoverongaps=False,
        hovertemplate="<b>%{y} × %{x}</b><br>r = %{z:.3f}<extra></extra>",
    ))

    # Borde brillante en la diagonal
    n = len(cols)
    for i in range(n):
        fig.add_shape(
            type="rect",
            x0=i - 0.5, x1=i + 0.5,
            y0=i - 0.5, y1=i + 0.5,
            line=dict(color=NEON, width=2),
        )

    fig.update_layout(
        title=dict(
            text="🔗 Matriz de Correlación — Triada de Desgaste",
            font=dict(color=NEON, size=14),
        ),
        paper_bgcolor=BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#ccd6f6", family="'Courier New', monospace"),
        xaxis=dict(
            tickfont=dict(size=12, color=NEON2),
            side="bottom",
        ),
        yaxis=dict(
            tickfont=dict(size=12, color=NEON2),
            autorange="reversed",
        ),
        margin=dict(l=20, r=20, t=55, b=20),
        height=380,
    )
    return fig


def scatter_burnout_desgaste(df: pd.DataFrame) -> go.Figure:
    """
    Scatterplot BURNOUT vs DESGASTE con línea de tendencia OLS y
    densidad marginal codificada por color.
    """
    cols_ok = all(c in df.columns for c in ['BURNOUT', 'DESGASTE'])
    if not cols_ok:
        return go.Figure()

    sub = df[['BURNOUT', 'DESGASTE']].dropna()

    # Línea de regresión manual
    z    = np.polyfit(sub['BURNOUT'], sub['DESGASTE'], 1)
    x_rng = np.linspace(sub['BURNOUT'].min(), sub['BURNOUT'].max(), 200)
    y_rng = np.polyval(z, x_rng)

    r = sub[['BURNOUT', 'DESGASTE']].corr().iloc[0, 1]

    fig = go.Figure()

    # Puntos
    fig.add_trace(go.Scatter(
        x=sub['BURNOUT'],
        y=sub['DESGASTE'],
        mode='markers',
        marker=dict(
            size=7,
            color=sub['BURNOUT'],
            colorscale=[[0, NEON2], [0.5, NEON], [1, NEON3]],
            opacity=0.65,
            showscale=False,
            line=dict(width=0),
        ),
        hovertemplate="Burnout: %{x}<br>Desgaste: %{y}<extra></extra>",
        name="Trabajadores",
    ))

    # Línea de tendencia
    fig.add_trace(go.Scatter(
        x=x_rng,
        y=y_rng,
        mode='lines',
        line=dict(color=NEON3, width=2.5, dash='dot'),
        name=f"Tendencia (r = {r:.2f})",
    ))

    fig.update_layout(
        title=dict(
            text=f"🔥 Burnout vs Desgaste  ·  r = {r:.3f}",
            font=dict(color=NEON, size=13),
        ),
        paper_bgcolor=BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#ccd6f6"),
        xaxis=dict(title="BURNOUT", gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.13)"),
        yaxis=dict(title="DESGASTE", gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.13)"),
        legend=dict(
            font=dict(color="#ccd6f6", size=10),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=20, r=20, t=50, b=20),
        height=360,
    )
    return fig


def scatter_burnout_somatizacion(df: pd.DataFrame) -> go.Figure:
    """
    Scatterplot BURNOUT vs SOMATIZACION con regresión y anotación r.
    """
    cols_ok = all(c in df.columns for c in ['BURNOUT', 'SOMATIZACION'])
    if not cols_ok:
        return go.Figure()

    sub = df[['BURNOUT', 'SOMATIZACION']].dropna()
    z    = np.polyfit(sub['BURNOUT'], sub['SOMATIZACION'], 1)
    x_rng = np.linspace(sub['BURNOUT'].min(), sub['BURNOUT'].max(), 200)
    y_rng = np.polyval(z, x_rng)
    r     = sub[['BURNOUT', 'SOMATIZACION']].corr().iloc[0, 1]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=sub['BURNOUT'],
        y=sub['SOMATIZACION'],
        mode='markers',
        marker=dict(
            size=7,
            color=sub['SOMATIZACION'],
            colorscale=[[0, NEON4], [0.5, NEON_GOLD], [1, NEON3]],
            opacity=0.65,
            showscale=False,
        ),
        hovertemplate="Burnout: %{x}<br>Somatización: %{y}<extra></extra>",
        name="Trabajadores",
    ))

    fig.add_trace(go.Scatter(
        x=x_rng,
        y=y_rng,
        mode='lines',
        line=dict(color=NEON_GOLD, width=2.5, dash='dot'),
        name=f"Tendencia (r = {r:.2f})",
    ))

    fig.update_layout(
        title=dict(
            text=f"🤒 Burnout vs Somatización  ·  r = {r:.3f}",
            font=dict(color=NEON, size=13),
        ),
        paper_bgcolor=BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#ccd6f6"),
        xaxis=dict(title="BURNOUT", gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.13)"),
        yaxis=dict(title="SOMATIZACION", gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.13)"),
        legend=dict(font=dict(color="#ccd6f6", size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=20, r=20, t=50, b=20),
        height=360,
    )
    return fig


def interpretacion_triada(df: pd.DataFrame) -> dict:
    """
    Devuelve un dict con la fuerza de correlación entre cada par
    para construir la narrativa dinámica en la app.
    """
    pares = [
        ('BURNOUT', 'DESGASTE'),
        ('BURNOUT', 'SOMATIZACION'),
        ('DESGASTE', 'SOMATIZACION'),
    ]
    resultados = {}
    for a, b in pares:
        if a in df.columns and b in df.columns:
            r = df[[a, b]].corr().iloc[0, 1]
            if abs(r) >= 0.7:
                fuerza = "muy fuerte"
            elif abs(r) >= 0.5:
                fuerza = "moderada-alta"
            elif abs(r) >= 0.3:
                fuerza = "moderada"
            else:
                fuerza = "débil"
            resultados[f"{a}_{b}"] = {"r": round(r, 3), "fuerza": fuerza}
    return resultados


# ══════════════════════════════════════════════════════════════
# 4.2 — ROL DEL LIDERAZGO
# ══════════════════════════════════════════════════════════════

def scatter_lider_satisfaccion(df: pd.DataFrame) -> go.Figure:
    """
    Scatterplot COMPROMISO_LIDER vs SATISFACCION.
    Color por cuadrante: protegido / en riesgo / mixto.
    """
    cols_ok = all(c in df.columns for c in ['COMPROMISO_LIDER', 'SATISFACCION'])
    if not cols_ok:
        return go.Figure()

    sub = df[['COMPROMISO_LIDER', 'SATISFACCION']].dropna()

    med_lider = sub['COMPROMISO_LIDER'].median()
    med_sat   = sub['SATISFACCION'].median()

    # Asignar cuadrante
    def cuadrante(row):
        if row['COMPROMISO_LIDER'] >= med_lider and row['SATISFACCION'] >= med_sat:
            return "✅ Protegido"
        elif row['COMPROMISO_LIDER'] < med_lider and row['SATISFACCION'] < med_sat:
            return "🔴 En riesgo"
        else:
            return "⚠️ Mixto"

    sub = sub.copy()
    sub['Cuadrante'] = sub.apply(cuadrante, axis=1)

    color_map = {
        "✅ Protegido": NEON4,
        "🔴 En riesgo": NEON3,
        "⚠️ Mixto":     NEON_GOLD,
    }

    z    = np.polyfit(sub['COMPROMISO_LIDER'], sub['SATISFACCION'], 1)
    x_rng = np.linspace(sub['COMPROMISO_LIDER'].min(), sub['COMPROMISO_LIDER'].max(), 200)
    y_rng = np.polyval(z, x_rng)
    r     = sub[['COMPROMISO_LIDER', 'SATISFACCION']].corr().iloc[0, 1]

    fig = go.Figure()

    for cuad, color in color_map.items():
        mask = sub['Cuadrante'] == cuad
        fig.add_trace(go.Scatter(
            x=sub.loc[mask, 'COMPROMISO_LIDER'],
            y=sub.loc[mask, 'SATISFACCION'],
            mode='markers',
            marker=dict(size=8, color=color, opacity=0.7, line=dict(width=0)),
            name=cuad,
            hovertemplate=f"{cuad}<br>Liderazgo: %{{x}}<br>Satisfacción: %{{y}}<extra></extra>",
        ))

    fig.add_trace(go.Scatter(
        x=x_rng, y=y_rng,
        mode='lines',
        line=dict(color=NEON, width=2.5, dash='dash'),
        name=f"Tendencia (r = {r:.2f})",
        showlegend=True,
    ))

    # Líneas de mediana
    fig.add_hline(y=med_sat,   line_dash="dot", line_color="rgba(255,255,255,0.2)",
                  annotation_text=f"Md Sat={med_sat:.1f}", annotation_font_color="rgba(255,255,255,0.35)")
    fig.add_vline(x=med_lider, line_dash="dot", line_color="rgba(255,255,255,0.2)",
                  annotation_text=f"Md Lider={med_lider:.1f}", annotation_font_color="rgba(255,255,255,0.35)")

    fig.update_layout(
        title=dict(
            text=f"🏆 Compromiso del Líder vs Satisfacción  ·  r = {r:.3f}",
            font=dict(color=NEON, size=13),
        ),
        paper_bgcolor=BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#ccd6f6"),
        xaxis=dict(title="COMPROMISO_LIDER", gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.13)"),
        yaxis=dict(title="SATISFACCION",     gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.13)"),
        legend=dict(font=dict(color="#ccd6f6", size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=20, r=20, t=55, b=20),
        height=390,
    )
    return fig


def scatter_lider_burnout(df: pd.DataFrame) -> go.Figure:
    """
    Scatterplot COMPROMISO_LIDER vs BURNOUT.
    Se espera relación negativa: más liderazgo → menos burnout.
    """
    cols_ok = all(c in df.columns for c in ['COMPROMISO_LIDER', 'BURNOUT'])
    if not cols_ok:
        return go.Figure()

    sub = df[['COMPROMISO_LIDER', 'BURNOUT']].dropna()

    z    = np.polyfit(sub['COMPROMISO_LIDER'], sub['BURNOUT'], 1)
    x_rng = np.linspace(sub['COMPROMISO_LIDER'].min(), sub['COMPROMISO_LIDER'].max(), 200)
    y_rng = np.polyval(z, x_rng)
    r     = sub[['COMPROMISO_LIDER', 'BURNOUT']].corr().iloc[0, 1]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=sub['COMPROMISO_LIDER'],
        y=sub['BURNOUT'],
        mode='markers',
        marker=dict(
            size=7,
            color=sub['BURNOUT'],
            colorscale=[[0, NEON4], [0.5, NEON_GOLD], [1, NEON3]],
            opacity=0.65,
            showscale=True,
            colorbar=dict(
                title=dict(text="Burnout", font=dict(color="#ccd6f6", size=10)),
                tickfont=dict(color="#ccd6f6"),
                thickness=12,
            ),
        ),
        hovertemplate="Liderazgo: %{x}<br>Burnout: %{y}<extra></extra>",
        name="Trabajadores",
        showlegend=False,
    ))

    fig.add_trace(go.Scatter(
        x=x_rng, y=y_rng,
        mode='lines',
        line=dict(color=NEON2, width=2.5, dash='dot'),
        name=f"Tendencia (r = {r:.2f})",
    ))

    direccion = "↘ relación protectora" if r < -0.2 else ("↗ relación de riesgo" if r > 0.2 else "≈ sin relación clara")

    fig.update_layout(
        title=dict(
            text=f"🧯 Compromiso del Líder vs Burnout  ·  r = {r:.3f}  ({direccion})",
            font=dict(color=NEON, size=13),
        ),
        paper_bgcolor=BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#ccd6f6"),
        xaxis=dict(title="COMPROMISO_LIDER", gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.13)"),
        yaxis=dict(title="BURNOUT",          gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.13)"),
        legend=dict(font=dict(color="#ccd6f6", size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=20, r=20, t=55, b=20),
        height=390,
    )
    return fig


def interpretacion_liderazgo(df: pd.DataFrame) -> dict:
    """
    Devuelve correlaciones liderazgo-satisfacción y liderazgo-burnout
    con etiquetas interpretativas.
    """
    pares = [
        ('COMPROMISO_LIDER', 'SATISFACCION'),
        ('COMPROMISO_LIDER', 'BURNOUT'),
    ]
    resultados = {}
    for a, b in pares:
        if a in df.columns and b in df.columns:
            r = df[[a, b]].corr().iloc[0, 1]
            if b == 'BURNOUT':
                if r < -0.5:
                    etiqueta = "fuerte factor protector"
                elif r < -0.2:
                    etiqueta = "moderado factor protector"
                else:
                    etiqueta = "efecto protector débil o nulo"
            else:
                if r > 0.5:
                    etiqueta = "fuertemente asociado a mayor satisfacción"
                elif r > 0.2:
                    etiqueta = "moderadamente asociado a mayor satisfacción"
                else:
                    etiqueta = "asociación débil con satisfacción"
            resultados[f"{a}__{b}"] = {"r": round(r, 3), "etiqueta": etiqueta}
    return resultados

# ================= APP PRINCIPAL =================

# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from funciones import es_numerica, plot_categorica, plot_numerica, plot_horas_semana, tabla_perfil_predominante
from funcionesgab import obtener_dimensiones, calcular_estadisticas_dimensiones, graficar_raincloud_dimensiones_por_lista, graficar_histograma_dimension, obtener_narrativa_distribucion, crear_ranking_riesgo
from funciones_acto3 import generar_boxplots_tipo_cargo, generar_boxplots_sector, generar_boxplots_modalidad
from funciones_acto5 import generar_analisis_satisfaccion_retiro
from funciones_acto6 import ejecutar_clustering, analizar_socio_demograficos_por_cluster

# ── Cargar datos ──────────────────────────────────────────────
df_limpio = pd.read_excel('bienestar_laboral_limpio(1).xlsx')

# ── Configuración ─────────────────────────────────────────────
st.set_page_config(page_title="Bienestar Laboral", layout="wide", page_icon="🧠")

# ── CSS Dark Mode con estilo neón ─────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #ffffff; }
    section[data-testid="stSidebar"] {
        background-color: #1a1d2e;
        border-right: 1px solid rgba(0,245,255,0.13);
    }
    .kpi-card {
        background: linear-gradient(135deg, #1a1d2e, #16213e);
        border: 1px solid rgba(0,245,255,0.27);
        border-radius: 12px;
        padding: 20px 12px;
        text-align: center;
        box-shadow: 0 0 15px rgba(0,245,255,0.13);
        min-height: 110px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }
    .kpi-value { font-size: 1.4rem; font-weight: 800; color: #00f5ff; margin: 4px 0; word-break: break-word; line-height: 1.2; }
    .kpi-label { font-size: 0.7rem; color: #8892b0; margin: 0; text-transform: uppercase; letter-spacing: 1px; line-height: 1.3; }
    .kpi-sub { font-size: 0.85rem; color: #ccd6f6; margin-top: 2px; }
    .section-title {
        font-size: 1rem; font-weight: 700; color: #00f5ff;
        text-transform: uppercase; letter-spacing: 2px;
        border-bottom: 1px solid rgba(0,245,255,0.27);
        padding-bottom: 8px; margin-bottom: 16px;
    }
    .stTabs [data-baseweb="tab"] { color: #8892b0; font-weight: 600; }
    .stTabs [aria-selected="true"] { color: #00f5ff !important; border-bottom: 2px solid #00f5ff !important; }
    .stSelectbox label { color: #8892b0; }
    .stDataFrame { border: 1px solid rgba(0,245,255,0.13); border-radius: 8px; }
    hr { border-color: rgba(0,245,255,0.13); }
    .narrativa-card {
        background: linear-gradient(135deg, #0d1b2a 0%, #1a1d2e 100%);
        border-left: 3px solid #00f5ff;
        border-radius: 0 10px 10px 0;
        padding: 16px 20px; margin: 8px 0 18px 0;
        color: #ccd6f6; font-size: 0.92rem; line-height: 1.7;
        box-shadow: 0 0 20px rgba(0,245,255,0.07);
    }
    .narrativa-card b { color: #00f5ff; }
    .narrativa-card .stat {
        display: inline-block; background: rgba(0,245,255,0.09);
        border: 1px solid rgba(0,245,255,0.27); border-radius: 6px;
        padding: 1px 8px; font-weight: 700; color: #00f5ff;
        font-family: 'Courier New', monospace; font-size: 0.88rem;
    }
    .sub-title {
        font-size: 0.85rem; font-weight: 700; color: #bf5fff;
        text-transform: uppercase; letter-spacing: 2px;
        margin: 24px 0 10px 0; border-bottom: 1px solid rgba(191,95,255,0.2);
        padding-bottom: 6px;
    }
    .insight-box {
        background: rgba(191,95,255,0.05); border: 1px solid rgba(191,95,255,0.2);
        border-radius: 10px; padding: 14px 18px; margin: 10px 0;
        font-size: 0.88rem; color: #ccd6f6; line-height: 1.6;
    }
    .insight-box .label {
        font-size: 0.72rem; color: #bf5fff; text-transform: uppercase;
        letter-spacing: 1.5px; font-weight: 700; margin-bottom: 4px;
    }
    .card {
        background: #1a1d2e; border: 1px solid rgba(0,245,255,0.13);
        border-radius: 12px; padding: 24px; margin-bottom: 20px;
    }
    .card p, .card li { color: #ccd6f6; line-height: 1.8; }
    .card strong { color: #00f5ff; }
</style>
""", unsafe_allow_html=True)

# ── Grupos de variables ───────────────────────────────────────
vars_contexto       = ['Zona_Vivienda', 'Estado_Civil', 'Numero_Hijos']
vars_socioeconomico = ['Nivel_Educativo', 'Estrato', 'Ingreso']
vars_laboral        = ['Sector', 'Tamaño_Empresa', 'Tipo_Contrato']
vars_condiciones    = ['Modalidad', 'Trabajo_Turnos', 'Horas_Semana']
vars_cargo          = ['Tipo_Cargo', 'Años_Experiencia', 'Antiguedad_Cargo']

grupos_map = {
    "Contexto general":       vars_contexto,
    "Perfil socioeconómico":  vars_socioeconomico,
    "Contexto laboral":       vars_laboral,
    "Condiciones de trabajo": vars_condiciones,
    "Perfil de cargo":        vars_cargo
}

NEON  = "#00f5ff"
NEON2 = "#bf5fff"
NEON3 = "#ff6b6b"

def aplicar_estilo(fig):
    fig.update_layout(
        paper_bgcolor="#1a1d2e", plot_bgcolor="#1a1d2e",
        font=dict(color="#ccd6f6", family="Inter, sans-serif"),
        title_font=dict(color="#00f5ff", size=14),
        margin=dict(l=20, r=20, t=45, b=20), height=320
    )
    return fig

def _badge(r):
    return f'<span class="stat">r = {r:+.3f}</span>'

def _fuerza_es(fuerza):
    icons = {"muy fuerte": "🔴", "moderada-alta": "🟠", "moderada": "🟡", "débil": "🟢"}
    return f"{icons.get(fuerza, '')} {fuerza}"

# ════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧠 Bienestar Laboral")
    st.markdown("<p style='color:#8892b0;font-size:0.8rem'>Análisis Exploratorio de Datos · 2026</p>", unsafe_allow_html=True)
    st.markdown("---")
    seccion = st.radio(
        "Navegación",
        [
            "👥 Perfil Sociodemográfico",
            "📊 Dimensiones Psicosociales",
            "📈 Diferencias entre trabajadores",
            "🔗 Relaciones entre dimensiones",
            "🎯 Satisfacción vs Retiro",
            "🔄 Perfiles de trabajadores",
            "📋 Conclusiones"
        ],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(f"<p style='color:#8892b0;font-size:0.75rem'>n = {len(df_limpio)} trabajadores<br>16 dimensiones psicosociales<br>21 variables sociodemográficas</p>", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# ACTO 1
# ════════════════════════════════════════════════════════════════
if seccion == "👥 Perfil Sociodemográfico":
    st.markdown("<p class='section-title'>Acto 1 — ¿Quiénes son los trabajadores?</p>", unsafe_allow_html=True)

    # ── Panel de filtros ──────────────────────────────────────────
    with st.expander("🎛️ Panel de filtros", expanded=True):
        f1, f2, f3, f4 = st.columns(4)

        with f1:
            opciones_sexo = ["Todos"] + sorted(df_limpio['Sexo'].dropna().unique().tolist())
            filtro_sexo = st.selectbox("Sexo", opciones_sexo)
        with f2:
            opciones_cargo = ["Todos"] + sorted(df_limpio['Tipo_Cargo'].dropna().unique().tolist())
            filtro_cargo = st.selectbox("Tipo de cargo", opciones_cargo)
        with f3:
            opciones_sector = ["Todos"] + sorted(df_limpio['Sector'].dropna().unique().tolist())
            filtro_sector = st.selectbox("Sector", opciones_sector)
        with f4:
            opciones_modalidad = ["Todos"] + sorted(df_limpio['Modalidad'].dropna().unique().tolist())
            filtro_modalidad = st.selectbox("Modalidad", opciones_modalidad)

    # ── Aplicar filtros ───────────────────────────────────────────
    df_filtrado = df_limpio.copy()

    if filtro_sexo != "Todos":
        df_filtrado = df_filtrado[df_filtrado['Sexo'] == filtro_sexo]
    if filtro_cargo != "Todos":
        df_filtrado = df_filtrado[df_filtrado['Tipo_Cargo'] == filtro_cargo]
    if filtro_sector != "Todos":
        df_filtrado = df_filtrado[df_filtrado['Sector'] == filtro_sector]
    if filtro_modalidad != "Todos":
        df_filtrado = df_filtrado[df_filtrado['Modalidad'] == filtro_modalidad]

    st.markdown(f"<p style='color:#8892b0;font-size:0.85rem'>Mostrando <b style='color:#00f5ff'>{len(df_filtrado)}</b> de {len(df_limpio)} trabajadores</p>", unsafe_allow_html=True)

    # ── KPIs ──────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    edad_media = round(df_filtrado['Edad'].mean(), 1)
    sexo_pred  = df_filtrado['Sexo'].mode()[0] if len(df_filtrado) > 0 else "N/A"
    modalidad  = df_filtrado['Modalidad'].mode()[0] if len(df_filtrado) > 0 else "N/A"
    cargo      = df_filtrado['Tipo_Cargo'].mode()[0] if len(df_filtrado) > 0 else "N/A"
    contrato   = df_filtrado['Tipo_Contrato'].mode()[0] if len(df_filtrado) > 0 else "N/A"

    with k1:
        st.markdown(f"<div class='kpi-card'><p class='kpi-label'>Edad promedio</p><p class='kpi-value'>{edad_media}</p><p class='kpi-sub'>años</p></div>", unsafe_allow_html=True)
    with k2:
        st.markdown(f"<div class='kpi-card'><p class='kpi-label'>Sexo predominante</p><p class='kpi-value' style='font-size:1.3rem'>{sexo_pred}</p><p class='kpi-sub'>&nbsp;</p></div>", unsafe_allow_html=True)
    with k3:
        st.markdown(f"<div class='kpi-card'><p class='kpi-label'>Modalidad</p><p class='kpi-value' style='font-size:1.2rem'>{modalidad}</p><p class='kpi-sub'>&nbsp;</p></div>", unsafe_allow_html=True)
    with k4:
        st.markdown(f"<div class='kpi-card'><p class='kpi-label'>Tipo de cargo</p><p class='kpi-value' style='font-size:1.1rem'>{cargo}</p><p class='kpi-sub'>&nbsp;</p></div>", unsafe_allow_html=True)
    with k5:
        st.markdown(f"<div class='kpi-card'><p class='kpi-label'>Contrato</p><p class='kpi-value' style='font-size:1.1rem'>{contrato}</p><p class='kpi-sub'>&nbsp;</p></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs por grupo ────────────────────────────────────────────
    tabs = st.tabs(list(grupos_map.keys()))
    for tab, (grupo, variables) in zip(tabs, grupos_map.items()):
        with tab:
            cols = st.columns(2)
            for i, var in enumerate(variables):
                with cols[i % 2]:
                    if var == 'Horas_Semana':
                        fig = plot_horas_semana(df_filtrado)
                    elif es_numerica(var, df_filtrado):
                        fig = plot_numerica(var, df_filtrado)
                    else:
                        fig = plot_categorica(var, df_filtrado)
                    fig = aplicar_estilo(fig)
                    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("<p class='section-title'>📋 Perfil predominante completo</p>", unsafe_allow_html=True)
    perfil = tabla_perfil_predominante(df_filtrado)
    st.dataframe(perfil, use_container_width=True, hide_index=True)
    
# ════════════════════════════════════════════════════════════════
# ACTO 2
# ════════════════════════════════════════════════════════════════
elif seccion == "📊 Dimensiones Psicosociales":
    st.markdown("<p class='section-title'>🔬 ¿Cómo están los trabajadores?</p>", unsafe_allow_html=True)

    dimensiones = obtener_dimensiones()
    tab1, tab2, tab3, tab4 = st.tabs([
        "Estadísticas Descriptivas", "Raincloud Plot",
        "Explorar Dimensiones", "Ranking de Riesgo"
    ])

    with tab1:
        st.markdown("### Dimensiones Psicosociales - ¿Qué miden?")
        descripciones_dimensiones = {
            'CTRL': '**Control del trabajo** · Capacidad de decidir cómo, cuándo y dónde hacer tu trabajo.',
            'PRESION_TIEMPO': '**Presión de tiempo** · Ritmo de trabajo, plazos ajustados y cantidad de tareas.',
            'COMPROMISO_LIDER': '**Compromiso del líder** · Qué tanto tu jefe te apoya y se preocupa por tu bienestar.',
            'APOYO_COMP': '**Apoyo de compañeros** · Ayuda y colaboración que recibes de tus colegas.',
            'CLARIDAD_ROL': '**Claridad de rol** · Qué tan claras son tus funciones y responsabilidades.',
            'CONFLICTO_ROL': '**Conflicto de rol** · Situaciones donde te piden hacer cosas contradictorias.',
            'GESTION_CAMBIO': '**Gestión del cambio** · Cómo la organización maneja los procesos de cambio.',
            'SALUD_MENTAL_ORG': '**Salud mental organizacional** · Políticas que protegen la salud mental.',
            'SATISFACCION': '**Satisfacción laboral** · Qué tan contento estás con tu trabajo.',
            'INTENCION_RETIRO': '**Intención de retiro** · Qué tanto has pensado en renunciar.',
            'CONF_FAM_TRAB': '**Conflicto Familia→Trabajo** · Cómo los problemas familiares afectan tu desempeño.',
            'CONF_TRAB_FAM': '**Conflicto Trabajo→Familia** · Cómo el trabajo afecta tu vida familiar.',
            'BURNOUT': '**Burnout / Agotamiento** · Cansancio extremo y desmotivación.',
            'BIENESTAR': '**Bienestar percibido** · Cómo evalúas tu salud mental y calidad de vida.',
            'SOMATIZACION': '**Somatización** · Síntomas físicos relacionados con el estrés.',
            'DESGASTE': '**Desgaste laboral** · Agotamiento emocional y físico acumulado.'
        }
        df_stats = calcular_estadisticas_dimensiones(df_limpio)
        dimension_seleccionada_desc = st.selectbox("**Selecciona una dimensión:**", dimensiones, key="sel_desc")
        st.markdown("---")
        st.markdown(f"### ¿Qué es **{dimension_seleccionada_desc}**?")
        st.markdown(descripciones_dimensiones.get(dimension_seleccionada_desc, "Descripción no disponible"))
        st.markdown("---")
        st.markdown("### Resultados en nuestra muestra")
        stats_fila = df_stats[df_stats['Dimensión'] == dimension_seleccionada_desc].iloc[0]
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("Promedio", stats_fila['Media'])
        with col2: st.metric("Mediana", stats_fila['Mediana'])
        with col3: st.metric("Desviación Estándar", stats_fila['DE'])
        with col4: st.metric("Rango", f"{stats_fila['Mín']} - {stats_fila['Máx']}")
        st.markdown("---")
        media = stats_fila['Media']
        dim = dimension_seleccionada_desc
        if dim in ['PRESION_TIEMPO', 'CONFLICTO_ROL', 'CONF_FAM_TRAB', 'CONF_TRAB_FAM', 'BURNOUT', 'DESGASTE', 'SOMATIZACION', 'INTENCION_RETIRO']:
            if media >= 4: interp = f"⚠️ **Preocupante**: Puntaje alto ({media}). Problema generalizado."
            elif media >= 2.5: interp = f"🟡 **Moderado**: Puntaje medio ({media}). Hay espacio para mejorar."
            else: interp = f"✅ **Bueno**: Puntaje bajo ({media}). No es un problema generalizado."
        else:
            if media >= 5: interp = f"✅ **Bueno**: Puntaje alto ({media}). Percepción positiva."
            elif media >= 3: interp = f"🟡 **Moderado**: Puntaje medio ({media}). Se puede fortalecer."
            else: interp = f"⚠️ **Preocupante**: Puntaje bajo ({media}). Carencia importante."
        st.info(interp)
        with st.expander("Ver tabla completa"):
            st.dataframe(df_stats, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("### ☁️ Diagnóstico Visual")
        df_stats = calcular_estadisticas_dimensiones(df_limpio)
        df_ranking = crear_ranking_riesgo(df_limpio)
        top1_riesgo = df_ranking.iloc[0]
        top1_dispersion = df_stats.loc[df_stats['DE'].idxmax()]
        mejor_protector = df_ranking.iloc[-1]
        kpi1, kpi3, kpi5 = st.columns(3)
        with kpi1:
            st.markdown(f"<div style='background:linear-gradient(135deg,#1a1d2e,#16213e);border:1px solid rgba(255,107,107,0.27);border-radius:10px;padding:12px;text-align:center'><p style='font-size:0.7rem;color:#8892b0;margin:0'>MAYOR RIESGO</p><p style='font-size:1rem;font-weight:bold;color:#ff6b6b;margin:5px 0'>{top1_riesgo['Dimensión']}</p><p style='font-size:1.3rem;font-weight:800;color:#ff6b6b;margin:0'>{top1_riesgo['Nivel de Riesgo']}</p></div>", unsafe_allow_html=True)
        with kpi3:
            st.markdown(f"<div style='background:linear-gradient(135deg,#1a1d2e,#16213e);border:1px solid rgba(0,245,255,0.27);border-radius:10px;padding:12px;text-align:center'><p style='font-size:0.7rem;color:#8892b0;margin:0'>MÁS DISPERSIÓN</p><p style='font-size:1rem;font-weight:bold;color:#00f5ff;margin:5px 0'>{top1_dispersion['Dimensión']}</p><p style='font-size:1.3rem;font-weight:800;color:#00f5ff;margin:0'>DE = {top1_dispersion['DE']}</p></div>", unsafe_allow_html=True)
        with kpi5:
            st.markdown(f"<div style='background:linear-gradient(135deg,#1a1d2e,#16213e);border:1px solid rgba(74,222,128,0.27);border-radius:10px;padding:12px;text-align:center'><p style='font-size:0.7rem;color:#8892b0;margin:0'>MEJOR PROTECTOR</p><p style='font-size:1rem;font-weight:bold;color:#4ade80;margin:5px 0'>{mejor_protector['Dimensión']}</p><p style='font-size:1.3rem;font-weight:800;color:#4ade80;margin:0'>{mejor_protector['Puntaje Promedio']}</p></div>", unsafe_allow_html=True)
        st.markdown("---")
        dims_1_5 = [d for d in ['CTRL','PRESION_TIEMPO','COMPROMISO_LIDER','APOYO_COMP','CLARIDAD_ROL','CONFLICTO_ROL','GESTION_CAMBIO','SALUD_MENTAL_ORG','BURNOUT'] if d in df_limpio.columns]
        dims_1_7 = [d for d in ['SATISFACCION','INTENCION_RETIRO','CONF_FAM_TRAB','CONF_TRAB_FAM','BIENESTAR','SOMATIZACION','DESGASTE'] if d in df_limpio.columns]
        with st.expander("📊 Escala 1-5 (Nunca → Siempre)", expanded=True):
            st.caption("*1 = Nunca, 5 = Siempre*")
            fig_1_5 = graficar_raincloud_dimensiones_por_lista(df_limpio, dims_1_5, titulo="Dimensiones Escala 1-5")
            st.plotly_chart(fig_1_5, use_container_width=True)
        with st.expander("📊 Escala 1-7", expanded=True):
            st.caption("*1 = Muy en desacuerdo/Nunca, 7 = Muy de acuerdo/Siempre*")
            fig_1_7 = graficar_raincloud_dimensiones_por_lista(df_limpio, dims_1_7, titulo="Dimensiones Escala 1-7")
            st.plotly_chart(fig_1_7, use_container_width=True)

    with tab3:
        st.markdown("### 📉 Explorar Distribución por Dimensión")
        dimension_seleccionada = st.selectbox("Selecciona una dimensión:", dimensiones, key="sel_hist")
        fig_hist = graficar_histograma_dimension(df_limpio, dimension_seleccionada)
        st.plotly_chart(fig_hist, use_container_width=True)
        narrativa = obtener_narrativa_distribucion(df_limpio, dimension_seleccionada)
        st.info(f"📌 {narrativa}")

    with tab4:
        st.markdown("### Ranking de Prioridades de Intervención")
        df_ranking = crear_ranking_riesgo(df_limpio)
        st.markdown("#### TOP 3 - MAYOR URGENCIA")
        top3 = df_ranking.head(3)
        cols = st.columns(3)
        for i, (_, row) in enumerate(top3.iterrows()):
            with cols[i]:
                st.markdown(f"<div style='background:linear-gradient(135deg,#1a1d2e,#16213e);border:1px solid rgba(255,107,107,0.27);border-radius:10px;padding:15px;text-align:center'><h3 style='color:#ff6b6b;margin:0'>#{i+1}</h3><p style='font-size:1.1rem;font-weight:bold;margin:10px 0'>{row['Dimensión']}</p><p style='color:#ff6b6b;font-size:1.3rem;margin:0'>{row['Nivel de Riesgo']}</p><p style='font-size:0.8rem;color:#8892b0'>{row['Tipo']}</p></div>", unsafe_allow_html=True)
        st.markdown("#### Ranking Completo")
        st.dataframe(df_ranking, use_container_width=True, hide_index=True)
        st.success(f"📌 Las tres dimensiones de mayor urgencia son **{top3.iloc[0]['Dimensión']}, {top3.iloc[1]['Dimensión']} y {top3.iloc[2]['Dimensión']}**.")

# ════════════════════════════════════════════════════════════════
# ACTO 3
# ════════════════════════════════════════════════════════════════
elif seccion == "📈 Diferencias entre trabajadores":
    st.markdown("<p class='section-title'>Acto 3 — Comparaciones por Perfil Laboral</p>", unsafe_allow_html=True)
    st.subheader('Comparación por Tipo de Cargo')
    for i, figura in enumerate(generar_boxplots_tipo_cargo(df_limpio).values()):
        st.plotly_chart(figura, use_container_width=True, key=f"cargo_{i}")
    st.subheader('Comparación por Sector')
    for i, figura in enumerate(generar_boxplots_sector(df_limpio).values()):
        st.plotly_chart(figura, use_container_width=True, key=f"sector_{i}")
    st.subheader('Comparación por Modalidad de Trabajo')
    for i, figura in enumerate(generar_boxplots_modalidad(df_limpio).values()):
        st.plotly_chart(figura, use_container_width=True, key=f"modalidad_{i}")

# ════════════════════════════════════════════════════════════════
# ACTO 4
# ════════════════════════════════════════════════════════════════
elif seccion == "🔗 Relaciones entre dimensiones":
    st.markdown("<p class='section-title'>Acto 4 — ¿Qué se relaciona con qué?</p>", unsafe_allow_html=True)
    st.markdown(
        "<div class='narrativa-card'>Empezamos a descubrir las <b>conexiones ocultas</b> entre las dimensiones. "
        "¿El Burnout, el Desgaste y la Somatización forman un síndrome? "
        "¿Qué papel juega el liderazgo en la protección o el deterioro del bienestar?</div>",
        unsafe_allow_html=True,
    )

    tab_triada, tab_lider = st.tabs(["🔥 4.1 — Triada de Desgaste", "🏆 4.2 — Rol del Liderazgo"])

    with tab_triada:
        interp = interpretacion_triada(df_limpio)
        partes = []
        for clave, vals in interp.items():
            a, b = clave.split("_", 1)
            partes.append(f"<b>{a}</b> × <b>{b}</b>: {_badge(vals['r'])} — correlación {_fuerza_es(vals['fuerza'])}")
        st.markdown(
            "<div class='narrativa-card'>Estas tres dimensiones forman un <b>síndrome de agotamiento</b>: "
            "cuando una sube, las otras tienden a subir también.<br><br>" + "<br>".join(partes) + "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<p class='sub-title'>Matriz de Correlación</p>", unsafe_allow_html=True)
        st.plotly_chart(matriz_correlacion_triada(df_limpio), use_container_width=True, key="fig_matriz")
        st.markdown("<p class='sub-title'>Dispersión entre dimensiones</p>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(scatter_burnout_desgaste(df_limpio), use_container_width=True, key="fig_bd")
        with col2:
            st.plotly_chart(scatter_burnout_somatizacion(df_limpio), use_container_width=True, key="fig_bs")
        st.markdown("<p class='sub-title'>¿Qué significa esto?</p>", unsafe_allow_html=True)
        for titulo, texto in [
            ("Síndrome unificado", "Las tres variables comparten una raíz común de agotamiento: emocional (Burnout), físico (Somatización) y sostenido (Desgaste)."),
            ("Implicación clínica", "Intervenir solo en una dimensión puede ser insuficiente. Se requiere un enfoque integral."),
            ("Señal temprana", "Monitorear Desgaste tempranamente puede servir como indicador preventivo antes de síntomas físicos."),
        ]:
            st.markdown(f"<div class='insight-box'><div class='label'>{titulo}</div>{texto}</div>", unsafe_allow_html=True)

    with tab_lider:
        interp_l = interpretacion_liderazgo(df_limpio)
        r_sat  = interp_l.get("COMPROMISO_LIDER__SATISFACCION", {}).get("r", "–")
        r_bur  = interp_l.get("COMPROMISO_LIDER__BURNOUT", {}).get("r", "–")
        et_sat = interp_l.get("COMPROMISO_LIDER__SATISFACCION", {}).get("etiqueta", "")
        et_bur = interp_l.get("COMPROMISO_LIDER__BURNOUT", {}).get("etiqueta", "")
        st.markdown(
            "<div class='narrativa-card'>El liderazgo actúa como <b>factor protector</b>.<br><br>"
            f"› Con Satisfacción: {_badge(r_sat) if isinstance(r_sat, float) else r_sat} — {et_sat}<br>"
            f"› Con Burnout: {_badge(r_bur) if isinstance(r_bur, float) else r_bur} — {et_bur}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<p class='sub-title'>Dispersión: Liderazgo y bienestar</p>", unsafe_allow_html=True)
        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(scatter_lider_satisfaccion(df_limpio), use_container_width=True, key="fig_ls")
        with col4:
            st.plotly_chart(scatter_lider_burnout(df_limpio), use_container_width=True, key="fig_lb")
        st.markdown("<p class='sub-title'>¿Qué significa esto?</p>", unsafe_allow_html=True)
        for titulo, texto in [
            ("El líder como regulador del clima", "El compromiso del líder es uno de los predictores más potentes del estado emocional del equipo."),
            ("Satisfacción: efecto directo", "Las políticas de desarrollo de líderes tienen retorno directo en la experiencia subjetiva del trabajo."),
            ("Recomendación organizacional", "Fortalecer el liderazgo intermedio puede ser la intervención de mayor impacto para reducir el desgaste."),
        ]:
            st.markdown(f"<div class='insight-box'><div class='label'>{titulo}</div>{texto}</div>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8892b0;font-size:0.75rem;text-align:center'>Correlación de Pearson · 2026</p>", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
# ACTO 5
# ════════════════════════════════════════════════════════════════
elif seccion == "🎯 Satisfacción vs Retiro":
    st.markdown("<p class='section-title'>Acto 5 — Satisfacción e Intención de Retiro</p>", unsafe_allow_html=True)
    resultados = generar_analisis_satisfaccion_retiro(df_limpio)
    
    st.subheader('Dispersión SATISFACCION vs INTENCION_RETIRO')
    st.plotly_chart(resultados['fig_scatter'], use_container_width=True, key="scatter_sat")
    
    st.subheader('Intención de Retiro por Cuartiles de Satisfacción')
    
    # Boxplot + Raincloud lado a lado
    col_box, col_rain = st.columns(2)
    
    with col_box:
        st.plotly_chart(resultados['fig_boxplot'], use_container_width=True, key="box_sat")
    
    with col_rain:
        from funciones_acto5 import crear_raincloud_unificado
        fig_raincloud = crear_raincloud_unificado(df_limpio)
        st.plotly_chart(fig_raincloud, use_container_width=True, key="raincloud_unified")
    
    st.markdown("""
    <div class='insight-box' style='margin-top: 10px;'>
    <div class='label'>🌧️ Leyendo el Raincloud:</div>
    <ul style='margin: 10px 0; font-size: 0.9rem;'>
        <li><b>Violín (área sombreada):</b> Representa la distribución suave de densidad - dónde están concentrados más datos</li>
        <li><b>Puntos dispersos:</b> Cada punto es un caso individual - permite ver si hay aglomeración o dispersión real</li>
        <li><b>Forma del violín:</b> Estrecha = más concentración; ancha = más dispersión. Colas largas = asimetría</li>
        <li><b>Observa:</b> Q1 es muy ancho (datos muy dispersos), Q4 es más estrecho (concentrados en valores bajos)</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Guía de interpretación del boxplot
    st.markdown("<p class='sub-title'>🎯 ¿Cómo leer este gráfico?</p>", unsafe_allow_html=True)
    st.markdown("""
    <div class='insight-box'>
    <div class='label'>Estructura del boxplot:</div>
    <ul style='margin: 10px 0; font-size: 0.95rem;'>
        <li><b>Línea dentro de la caja (mediana):</b> El valor que divide al grupo por la mitad (50% arriba, 50% abajo)</li>
        <li><b>Caja (IQR - Intercuartílico):</b> Donde está el 50% central de los datos (entre percentil 25 y 75)</li>
        <li><b>Bigotes (whiskers):</b> Extienden hasta ~1.5 veces el rango intercuartílico</li>
        <li><b>Puntos fuera (outliers):</b> Casos individuales que se desvían significativamente del patrón</li>
    </ul>
    <p style='margin: 10px 0; font-style: italic;'>
    <b>En este análisis:</b> Observa cómo la posición y tamaño de cada caja muestra 
    cómo cambia la distribución de intención de retiro conforme aumenta la satisfacción laboral.
    </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Narrativa detallada con formato mejorado
    st.markdown("<p class='sub-title'>📊 Análisis Estadístico Detallado</p>", unsafe_allow_html=True)
    narrativa_lines = resultados['narrativa'].split('\n')
    narrativa_html = '<br>'.join(narrativa_lines)
    st.markdown(f"<div class='card'><p style='line-height: 1.8;'>{narrativa_html}</p></div>", unsafe_allow_html=True)
    
    # Tabla de medias
    st.markdown("<p class='sub-title'>Media de Intención de Retiro por Cuartil</p>", unsafe_allow_html=True)
    st.dataframe(resultados['tabla'], use_container_width=True, hide_index=True)
    
    # Tabla estadística detallada
    with st.expander("📊 Estadísticas detalladas por cuartil (mediana, asimetría, curtosis)"):
        stats_df = pd.DataFrame({
            'Cuartil': list(resultados['stats'].keys()),
            'Mediana': [f"{v['mediana']:.2f}" for v in resultados['stats'].values()],
            'Media': [f"{v['media']:.2f}" for v in resultados['stats'].values()],
            'Desv. Estándar': [f"{v['std']:.2f}" for v in resultados['stats'].values()],
            'Asimetría': [f"{v['skewness']:.2f}" for v in resultados['stats'].values()],
            'Curtosis': [f"{v['kurtosis']:.2f}" for v in resultados['stats'].values()],
            'IQR [Q25-Q75]': [f"[{v['q25']:.1f}, {v['q75']:.1f}]" for v in resultados['stats'].values()],
            'N': [int(v['n']) for v in resultados['stats'].values()]
        })
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
    # ════════════════════════════════════════════════════════════════
# ACTO 6
# ════════════════════════════════════════════════════════════════
elif seccion == "🔄 Perfiles de trabajadores":

    st.markdown(
        "<p class='section-title'>Acto 6 — Clustering de Perfiles Psicosociales</p>",
        unsafe_allow_html=True
    )

    # ───────────────────────────────────────────────────────────
    # EJECUTAR CLUSTERING
    # ───────────────────────────────────────────────────────────
    resultados = ejecutar_clustering(df_limpio)

    df_clusters = resultados['df_limpio'].copy()

    # asegurar strings
    df_clusters['Cluster'] = df_clusters['Cluster'].astype(str)

    # ───────────────────────────────────────────────────────────
    # FILTRO
    # ───────────────────────────────────────────────────────────
    st.markdown("### 🎛️ Filtro de Clusters")

    clusters_disponibles = sorted(
        df_clusters['Cluster'].astype(str).unique()
    )

    clusters_seleccionados = st.multiselect(
        "Selecciona clusters:",
        options=clusters_disponibles,
        default=clusters_disponibles
    )

    if len(clusters_seleccionados) == 0:
        st.warning("Selecciona al menos un cluster.")
        st.stop()

    # dataframe filtrado
    df_filtrado = df_clusters[
        df_clusters['Cluster'].isin(clusters_seleccionados)
    ]

    st.markdown("---")

    # ───────────────────────────────────────────────────────────
    # MÉTODO DEL CODO
    # ───────────────────────────────────────────────────────────
    st.subheader('Método del Codo')
    st.pyplot(resultados['fig_codo'])

    # ───────────────────────────────────────────────────────────
    # MEDIAS FILTRADAS
    # ───────────────────────────────────────────────────────────
    st.subheader('Medias por Cluster')

    cluster_means_filtrado = resultados['cluster_means'].copy()
    cluster_means_filtrado.index = cluster_means_filtrado.index.astype(str)

    cluster_means_filtrado = cluster_means_filtrado.loc[
        clusters_seleccionados
    ]

    st.dataframe(
        cluster_means_filtrado,
        use_container_width=True
    )

    # ───────────────────────────────────────────────────────────
    # HEATMAP FILTRADO
    # ───────────────────────────────────────────────────────────
    st.subheader('Heatmap de Clusters')

    import matplotlib.pyplot as plt
    import seaborn as sns

    fig_heat, ax_heat = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        cluster_means_filtrado.transpose(),
        annot=True,
        cmap='viridis',
        fmt='.2f',
        linewidths=.5,
        cbar_kws={'label': 'Valor Medio de la Dimensión'},
        ax=ax_heat
    )

    ax_heat.set_title(
        'Heatmap de las Medias de las Dimensiones por Cluster'
    )

    ax_heat.set_xlabel('Cluster')
    ax_heat.set_ylabel('Dimensión Psicosocial')

    st.pyplot(fig_heat)

    # ───────────────────────────────────────────────────────────
    # RADAR FILTRADO
    # ───────────────────────────────────────────────────────────
    st.subheader('Radar Chart de Clusters')

    import plotly.graph_objects as go
    from sklearn.preprocessing import MinMaxScaler

    fig_radar_filtrado = go.Figure()

    radar_df = cluster_means_filtrado.copy()

    scaler_radar = MinMaxScaler()

    radar_scaled = pd.DataFrame(
        scaler_radar.fit_transform(radar_df),
        columns=radar_df.columns,
        index=radar_df.index
    )

    for cluster in radar_scaled.index:

        fig_radar_filtrado.add_trace(
            go.Scatterpolar(
                r=radar_scaled.loc[cluster].values,
                theta=radar_scaled.columns,
                fill='toself',
                name=f'Cluster {cluster}'
            )
        )

    fig_radar_filtrado.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        title='Perfiles de Clusters (Filtrados)',
        template='plotly_dark',
        height=700
    )

    st.plotly_chart(
        fig_radar_filtrado,
        use_container_width=True,
        key='radar_cluster_filtrado'
    )

    # ───────────────────────────────────────────────────────────
    # EXPLICACIÓN
    # ───────────────────────────────────────────────────────────
    st.markdown("""
<div class='card'>
<p>
El gráfico radar representa cada dimensión como un eje alrededor de un círculo.
Cada cluster dibuja un área cerrada.
</p>

<ul>
<li>Áreas similares → clusters parecidos.</li>
<li>Diferencias grandes → perfiles distintos.</li>
<li>Picos altos → dimensiones dominantes.</li>
<li>Burnout + Somatización + Retiro altos → perfil de desgaste.</li>
</ul>

<p>
La visualización permite comparar rápidamente los perfiles psicosociales.
</p>
</div>
""", unsafe_allow_html=True)

    # ───────────────────────────────────────────────────────────
    # DESCRIPCIONES
    # ───────────────────────────────────────────────────────────
    st.subheader('Descripción de Clusters')

    for cluster, descripcion in resultados['descripciones'].items():

        if cluster in clusters_seleccionados:
            st.markdown(
                f"**Cluster {cluster}:** {descripcion}"
            )

    # ───────────────────────────────────────────────────────────
    # VARIABLES SOCIODEMOGRÁFICAS
    # ───────────────────────────────────────────────────────────
    cols_socio = [
        col for col in resultados['df_limpio'].columns
        if col not in resultados['dimensiones']
        and col != 'Cluster'
        and col not in ['ID', 'IR1_corregido']
    ]

    st.subheader('Análisis Sociodemográfico por Cluster')

    resultados_socio = analizar_socio_demograficos_por_cluster(
        df_filtrado,
        cols_socio
    )

    for i, (variable, contenido) in enumerate(resultados_socio.items()):

        st.markdown(f'### {variable}')

        st.dataframe(
            contenido['tabla'],
            use_container_width=True
        )

        st.plotly_chart(
            contenido['figura'],
            use_container_width=True,
            key=f"socio_{i}"
        )
        
# ════════════════════════════════════════════════════════════════
# ACTO 7 — CONCLUSIONES
# ════════════════════════════════════════════════════════════════
elif seccion == "📋 Conclusiones":
    st.markdown("<p class='section-title'>Acto 7 — Conclusiones y Recomendaciones</p>", unsafe_allow_html=True)

    st.markdown("""
<div class='card'>
<p>Basándonos en los análisis bivariados y de clustering, las tres dimensiones psicosociales más críticas que impactan la 'Intención de Retiro' son:</p>
<ol>
<li><strong>Satisfacción Laboral (SATISFACCION):</strong> Demostró la correlación negativa más fuerte con la intención de retiro.</li>
<li><strong>Burnout (BURNOUT):</strong> Presentó una de las correlaciones positivas más fuertes con la intención de retiro.</li>
<li><strong>Bienestar (BIENESTAR):</strong> Mostró una fuerte correlación negativa con la intención de retiro.</li>
</ol>
<p>Estas tres dimensiones son puntos clave para cualquier estrategia de retención de talento.</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class='card'>
<p><strong>Para el Cluster 1 (Alto Riesgo):</strong> Intervención urgente — programas de gestión del estrés, apoyo psicológico, revisión de cargas laborales.</p>
<p><strong>Para el Cluster 0 (Moderadamente Comprometidos):</strong> Fortalecer el compromiso — liderazgo empático, rutas de carrera, feedback continuo.</p>
<p><strong>Para el Cluster 2 (Resilientes y Satisfechos):</strong> Mantener el nivel — reconocimiento, roles de liderazgo, espacios de innovación.</p>
<p><strong>Recomendaciones Generales:</strong> Cultura de bienestar, comunicación transparente sobre cambios, medición periódica de dimensiones psicosociales.</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("""
<div class='card'>
<p><strong>Limitaciones del estudio:</strong></p>
<ol>
<li><strong>Muestra específica</strong> de 400 empleados — generalizar con precaución.</li>
<li><strong>Datos transversales</strong> — permiten correlaciones, no causalidad.</li>
<li><strong>Autoinforme</strong> — posibles sesgos de deseabilidad social.</li>
<li><strong>K-Means</strong> es sensible a parámetros iniciales.</li>
<li><strong>Variables excluidas</strong> que podrían influir en la intención de retiro.</li>
</ol>
</div>
""", unsafe_allow_html=True)
