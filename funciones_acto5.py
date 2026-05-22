import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import pearsonr, skew, kurtosis
import numpy as np


PALETA = ['#4C78A8', '#F58518', '#54A24B', '#E45756']


def create_quartile_bins(df, variable):

    etiquetas = [
        'Q1 · Muy bajo',
        'Q2 · Bajo',
        'Q3 · Alto',
        'Q4 · Muy alto'
    ]

    df[f'CUARTIL_{variable}'] = pd.qcut(
        df[variable],
        q=4,
        labels=etiquetas
    )

    return df


def generar_analisis_satisfaccion_retiro(df_limpio):

    r, p = pearsonr(
        df_limpio['SATISFACCION'],
        df_limpio['INTENCION_RETIRO']
    )

    trendline = 'ols'
    trendline_note = ''

    try:
        import statsmodels.api  # noqa: F401
    except ImportError:
        trendline = None
        trendline_note = (
            ' (línea de tendencia desactivada: falta statsmodels)'
        )

    # =========================================================
    # SCATTER
    # =========================================================

    fig_satisfaccion_retiro = px.scatter(
        df_limpio,
        x='SATISFACCION',
        y='INTENCION_RETIRO',

        title=(
            f'Dispersión de Satisfacción vs. Intención de Retiro '
            f'(r={r:.2f}, p={p:.3f}){trendline_note}'
        ),

        trendline=trendline,

        color_discrete_sequence=['#9467BD'],

        template='plotly_dark',

        height=400
    )

    fig_satisfaccion_retiro.update_layout(
        paper_bgcolor='#0f1117',
        plot_bgcolor='#0f1117',
        font=dict(color='white')
    )

    # =========================================================
    # CUARTILES
    # =========================================================

    df_limpio_copy_temp = df_limpio.copy()

    df_limpio_copy_temp = create_quartile_bins(
        df_limpio_copy_temp,
        'SATISFACCION'
    )

    df_limpio['CUARTIL_SATISFACCION'] = (
        df_limpio_copy_temp['CUARTIL_SATISFACCION']
    )

    # =========================================================
    # BOXPLOT
    # =========================================================

    fig_retiro_por_satisfaccion_cuartiles = px.box(

        df_limpio,

        x='CUARTIL_SATISFACCION',

        y='INTENCION_RETIRO',

        title='Intención de Retiro por Cuartiles de Satisfacción',

        color='CUARTIL_SATISFACCION',

        color_discrete_sequence=PALETA,

        template='plotly_dark',

        category_orders={
            'CUARTIL_SATISFACCION': [
                'Q1 · Muy bajo',
                'Q2 · Bajo',
                'Q3 · Alto',
                'Q4 · Muy alto'
            ]
        },

        height=400
    )

    fig_retiro_por_satisfaccion_cuartiles.update_layout(

        xaxis_title='Cuartil de Satisfacción',

        yaxis_title='Intención de Retiro',

        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        ),

        paper_bgcolor='#0f1117',
        plot_bgcolor='#0f1117',

        font=dict(color='white')
    )

    # =========================================================
    # TABLA MEDIAS
    # =========================================================

    retiro_por_cuartil = (

        df_limpio

        .groupby('CUARTIL_SATISFACCION')['INTENCION_RETIRO']

        .mean()

        .reset_index()
    )

    retiro_por_cuartil.columns = [

        'Nivel Satisfacción',

        'Media Intención de Retiro'
    ]

    # =========================================================
    # ESTADÍSTICAS DETALLADAS
    # =========================================================

    stats_por_cuartil = {}

    for cuartil in [

        'Q1 · Muy bajo',

        'Q2 · Bajo',

        'Q3 · Alto',

        'Q4 · Muy alto'
    ]:

        datos = df_limpio[
            df_limpio['CUARTIL_SATISFACCION'] == cuartil
        ]['INTENCION_RETIRO'].values

        stats_por_cuartil[cuartil] = {

            'media': np.mean(datos),

            'mediana': np.median(datos),

            'std': np.std(datos),

            'skewness': skew(datos),

            'kurtosis': kurtosis(datos),

            'q25': np.percentile(datos, 25),

            'q75': np.percentile(datos, 75),

            'n': len(datos)
        }

    # =========================================================
    # NARRATIVA
    # =========================================================

    mean_q1 = stats_por_cuartil['Q1 · Muy bajo']['media']

    mean_q4 = stats_por_cuartil['Q4 · Muy alto']['media']

    median_q3 = stats_por_cuartil['Q3 · Alto']['mediana']

    median_q4 = stats_por_cuartil['Q4 · Muy alto']['mediana']

    if mean_q4 != 0:

        ratio = mean_q1 / mean_q4

        narrativa_principal = (

            f"🔴 Contradicción paradójica: "

            f"El 25% con menor satisfacción (Q1) "

            f"muestra intención de retiro "

            f"{ratio:.1f}x mayor que Q4."
        )

    else:

        narrativa_principal = (

            "No se puede calcular el ratio: "

            "intención de retiro en Q4 es cero."
        )

    narrativa_distribucion = (

        f"📊 Patrón de dispersión:\n"

        f"• Q1 (Muy baja satisfacción): "

        f"Distribuido ampliamente "

        f"(DE≈{stats_por_cuartil['Q1 · Muy bajo']['std']:.1f}).\n"

        f"• Q3 (Alta satisfacción): "

        f"Mediana≈{median_q3:.1f}.\n"

        f"• Q4 (Muy alta satisfacción): "

        f"Valores más bajos "

        f"(mediana≈{median_q4:.1f})."
    )

    narrativa_interpretacion = (

        f"🎯 Interpretación:\n"

        f"La mayoría de personas con Q4 "

        f"tiene intención de retiro menor que Q3.\n"

        f"La alta satisfacción aparece asociada "

        f"a menor intención de retiro."
    )

    narrativa_completa = (

        f"{narrativa_principal}\n\n"

        f"{narrativa_distribucion}\n\n"

        f"{narrativa_interpretacion}"
    )

    return {

        'fig_scatter': fig_satisfaccion_retiro,

        'fig_boxplot': fig_retiro_por_satisfaccion_cuartiles,

        'tabla': retiro_por_cuartil,

        'narrativa': narrativa_completa,

        'stats': stats_por_cuartil
    }


# =============================================================
# RAINCLOUD HORIZONTAL
# =============================================================
def crear_raincloud_unificado(df_limpio):

    """
    Raincloud horizontal REAL
    """

    df_for_plot = df_limpio.copy()

    df_for_plot = create_quartile_bins(
        df_for_plot,
        'SATISFACCION'
    )

    cuartiles = [

        'Q1 · Muy bajo',

        'Q2 · Bajo',

        'Q3 · Alto',

        'Q4 · Muy alto'
    ]

    colores_dict = {

        'Q1 · Muy bajo': PALETA[0],

        'Q2 · Bajo': PALETA[1],

        'Q3 · Alto': PALETA[2],

        'Q4 · Muy alto': PALETA[3]
    }

    fig = go.Figure()

    # =========================================================
    # POSICIONES VERTICALES
    # =========================================================

    posiciones = {
        'Q1 · Muy bajo': 3,
        'Q2 · Bajo': 2,
        'Q3 · Alto': 1,
        'Q4 · Muy alto': 0
    }

    for cuartil in cuartiles:

        datos = df_for_plot[
            df_for_plot['CUARTIL_SATISFACCION'] == cuartil
        ]['INTENCION_RETIRO'].values

        pos = posiciones[cuartil]

        # =====================================================
        # VIOLÍN
        # =====================================================

        fig.add_trace(

            go.Violin(

                x=datos,

                y=[pos] * len(datos),

                orientation='h',

                side='positive',

                width=0.75,

                points=False,

                meanline_visible=True,

                line_color=colores_dict[cuartil],

                fillcolor=colores_dict[cuartil],

                opacity=0.65,

                name=cuartil,

                showlegend=False
            )
        )

        # =====================================================
        # JITTER POINTS
        # =====================================================

        y_jitter = np.random.normal(
            loc=pos - 0.18,
            scale=0.045,
            size=len(datos)
        )

        fig.add_trace(

            go.Scatter(

                x=datos,

                y=y_jitter,

                mode='markers',

                marker=dict(

                    size=5,

                    opacity=0.35,

                    color=colores_dict[cuartil]
                ),

                hovertemplate=

                '<b>%{customdata}</b><br>'

                'Intención Retiro: %{x:.2f}'

                '<extra></extra>',

                customdata=[cuartil] * len(datos),

                showlegend=False
            )
        )

    # =========================================================
    # LAYOUT
    # =========================================================

    fig.update_layout(

        title=dict(

            text='Distribución Completa: Intención de Retiro por Cuartiles de Satisfacción',

            x=0.5
        ),

        template='plotly_dark',

        height=550,

        hovermode='closest',

        paper_bgcolor='#0f1117',

        plot_bgcolor='#0f1117',

        margin=dict(
            l=140,
            r=40,
            t=80,
            b=60
        ),

        xaxis=dict(

            title='Intención de Retiro',

            range=[0, 6.5],

            gridcolor='rgba(255,255,255,0.08)',

            zeroline=False,

            tickfont=dict(size=12)
        ),

        yaxis=dict(

            title='Cuartil de Satisfacción',

            tickmode='array',

            tickvals=[3, 2, 1, 0],

            ticktext=cuartiles,

            range=[-0.6, 3.6],

            gridcolor='rgba(255,255,255,0.04)',

            tickfont=dict(size=13)
        )
    )

    return fig