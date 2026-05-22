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
        xaxis=dict(title="BURNOUT", gridcolor="#ffffff11", zerolinecolor="#ffffff22"),
        yaxis=dict(title="DESGASTE", gridcolor="#ffffff11", zerolinecolor="#ffffff22"),
        legend=dict(
            font=dict(color="#ccd6f6", size=10),
            bgcolor="#00000000",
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
        xaxis=dict(title="BURNOUT", gridcolor="#ffffff11", zerolinecolor="#ffffff22"),
        yaxis=dict(title="SOMATIZACION", gridcolor="#ffffff11", zerolinecolor="#ffffff22"),
        legend=dict(font=dict(color="#ccd6f6", size=10), bgcolor="#00000000"),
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
    fig.add_hline(y=med_sat,   line_dash="dot", line_color="#ffffff33",
                  annotation_text=f"Md Sat={med_sat:.1f}", annotation_font_color="#ffffff55")
    fig.add_vline(x=med_lider, line_dash="dot", line_color="#ffffff33",
                  annotation_text=f"Md Lider={med_lider:.1f}", annotation_font_color="#ffffff55")

    fig.update_layout(
        title=dict(
            text=f"🏆 Compromiso del Líder vs Satisfacción  ·  r = {r:.3f}",
            font=dict(color=NEON, size=13),
        ),
        paper_bgcolor=BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#ccd6f6"),
        xaxis=dict(title="COMPROMISO_LIDER", gridcolor="#ffffff11", zerolinecolor="#ffffff22"),
        yaxis=dict(title="SATISFACCION",     gridcolor="#ffffff11", zerolinecolor="#ffffff22"),
        legend=dict(font=dict(color="#ccd6f6", size=10), bgcolor="#00000000"),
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
        xaxis=dict(title="COMPROMISO_LIDER", gridcolor="#ffffff11", zerolinecolor="#ffffff22"),
        yaxis=dict(title="BURNOUT",          gridcolor="#ffffff11", zerolinecolor="#ffffff22"),
        legend=dict(font=dict(color="#ccd6f6", size=10), bgcolor="#00000000"),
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