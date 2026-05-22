import streamlit as st
import pandas as pd
from funciones_acto4 import (
    matriz_correlacion_triada,
    scatter_burnout_desgaste,
    scatter_burnout_somatizacion,
    interpretacion_triada,
    scatter_lider_satisfaccion,
    scatter_lider_burnout,
    interpretacion_liderazgo,
)

# ── Estilo de tarjeta narrativa ───────────────────────────────
_CSS_ACTO4 = """
<style>
.narrativa-card {
    background: linear-gradient(135deg, #0d1b2a 0%, #1a1d2e 100%);
    border-left: 3px solid #00f5ff;
    border-radius: 0 10px 10px 0;
    padding: 16px 20px;
    margin: 8px 0 18px 0;
    color: #ccd6f6;
    font-size: 0.92rem;
    line-height: 1.7;
    box-shadow: 0 0 20px #00f5ff11;
}
.narrativa-card b { color: #00f5ff; }
.narrativa-card .stat {
    display: inline-block;
    background: #00f5ff18;
    border: 1px solid #00f5ff44;
    border-radius: 6px;
    padding: 1px 8px;
    font-weight: 700;
    color: #00f5ff;
    font-family: 'Courier New', monospace;
    font-size: 0.88rem;
}
.sub-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #bf5fff;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin: 24px 0 10px 0;
    border-bottom: 1px solid #bf5fff33;
    padding-bottom: 6px;
}
.insight-box {
    background: #bf5fff0d;
    border: 1px solid #bf5fff33;
    border-radius: 10px;
    padding: 14px 18px;
    margin: 10px 0;
    font-size: 0.88rem;
    color: #ccd6f6;
    line-height: 1.6;
}
.insight-box .label {
    font-size: 0.72rem;
    color: #bf5fff;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 700;
    margin-bottom: 4px;
}
</style>
"""


def _badge(r: float) -> str:
    """Genera HTML de badge con el valor r."""
    return f'<span class="stat">r = {r:+.3f}</span>'


def _fuerza_es(fuerza: str) -> str:
    icons = {
        "muy fuerte":      "🔴",
        "moderada-alta":   "🟠",
        "moderada":        "🟡",
        "débil":           "🟢",
    }
    return f"{icons.get(fuerza, '')} {fuerza}"


def render_acto4(df: pd.DataFrame) -> None:
    """
    Renderiza el Acto 4 completo dentro de la app de Streamlit.
    Llamar con: render_acto4(df_limpio)
    """
    st.markdown(_CSS_ACTO4, unsafe_allow_html=True)

    # ── Encabezado ────────────────────────────────────────────
    st.markdown(
        "<p class='section-title'>Acto 4 — ¿Qué se relaciona con qué? (Bivariado Grupo 2)</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='narrativa-card'>"
        "Empezamos a descubrir las <b>conexiones ocultas</b> entre las dimensiones. "
        "¿El Burnout, el Desgaste y la Somatización forman un síndrome? "
        "¿Qué papel juega el liderazgo en la protección o el deterioro del bienestar?"
        "</div>",
        unsafe_allow_html=True,
    )

    # ════════════════════════════════════════════════════════
    # TAB 4.1 — Triada de desgaste  |  TAB 4.2 — Liderazgo
    # ════════════════════════════════════════════════════════
    tab_triada, tab_lider = st.tabs([
        "🔥 4.1 — Triada de Desgaste",
        "🏆 4.2 — Rol del Liderazgo",
    ])

    # ────────────────────────────────────────────────────────
    # TAB 4.1
    # ────────────────────────────────────────────────────────
    with tab_triada:

        interp = interpretacion_triada(df)

        # Narrativa introductoria
        partes = []
        for clave, vals in interp.items():
            a, b = clave.split("_", 1)
            partes.append(
                f"<b>{a}</b> × <b>{b}</b>: {_badge(vals['r'])} — correlación "
                f"{_fuerza_es(vals['fuerza'])}"
            )

        st.markdown(
            "<div class='narrativa-card'>"
            "Estas tres dimensiones forman un <b>síndrome de agotamiento</b>: "
            "cuando una sube, las otras tienden a subir también. "
            "Los datos muestran:<br><br>"
            + "<br>".join(partes)
            + "</div>",
            unsafe_allow_html=True,
        )

        # Matriz de correlación — ocupa el ancho completo
        st.markdown("<p class='sub-title'>Matriz de Correlación</p>", unsafe_allow_html=True)
        fig_matriz = matriz_correlacion_triada(df)
        st.plotly_chart(fig_matriz, use_container_width=True, key="fig_matriz")

        st.markdown("<br>", unsafe_allow_html=True)

        # Scatterplots en dos columnas
        st.markdown("<p class='sub-title'>Dispersión entre dimensiones</p>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)

        with col1:
            fig_bd = scatter_burnout_desgaste(df)
            st.plotly_chart(fig_bd, use_container_width=True, key="fig_bd")

        with col2:
            fig_bs = scatter_burnout_somatizacion(df)
            st.plotly_chart(fig_bs, use_container_width=True, key="fig_bs")

        # Bloque de insights
        st.markdown("<p class='sub-title'>¿Qué significa esto?</p>", unsafe_allow_html=True)
        insights_triada = [
            ("Síndrome unificado",
             "Las tres variables no se mueven de forma independiente: "
             "comparten una raíz común de agotamiento que se manifiesta "
             "en lo emocional (Burnout), lo físico (Somatización) y el desgaste sostenido."),
            ("Implicación clínica",
             "Intervenir solo en una dimensión puede ser insuficiente. "
             "Las estrategias de bienestar deberían abordar el síndrome "
             "de forma integral: gestión emocional + salud física + recarga de recursos."),
            ("Señal temprana",
             "La Somatización suele surgir cuando el Burnout ya está "
             "instalado. Monitorear Desgaste tempranamente puede servir "
             "como indicador preventivo antes de que aparezcan síntomas físicos."),
        ]
        for titulo, texto in insights_triada:
            st.markdown(
                f"<div class='insight-box'>"
                f"<div class='label'>{titulo}</div>"
                f"{texto}"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ────────────────────────────────────────────────────────
    # TAB 4.2
    # ────────────────────────────────────────────────────────
    with tab_lider:

        interp_l = interpretacion_liderazgo(df)

        # Extraer valores para la narrativa
        r_sat = interp_l.get("COMPROMISO_LIDER__SATISFACCION", {}).get("r", "–")
        r_bur = interp_l.get("COMPROMISO_LIDER__BURNOUT",      {}).get("r", "–")
        et_sat = interp_l.get("COMPROMISO_LIDER__SATISFACCION", {}).get("etiqueta", "")
        et_bur = interp_l.get("COMPROMISO_LIDER__BURNOUT",      {}).get("etiqueta", "")

        st.markdown(
            "<div class='narrativa-card'>"
            "El liderazgo actúa como <b>factor protector</b>: a mayor compromiso del líder, "
            "menor Burnout y mayor satisfacción laboral.<br><br>"
            f"› Con Satisfacción: {_badge(r_sat) if isinstance(r_sat, float) else r_sat} — {et_sat}<br>"
            f"› Con Burnout: {_badge(r_bur) if isinstance(r_bur, float) else r_bur} — {et_bur}"
            "</div>",
            unsafe_allow_html=True,
        )

        # Scatterplots
        st.markdown("<p class='sub-title'>Dispersión: Liderazgo y bienestar</p>", unsafe_allow_html=True)
        col3, col4 = st.columns(2)

        with col3:
            fig_ls = scatter_lider_satisfaccion(df)
            st.plotly_chart(fig_ls, use_container_width=True, key="fig_ls")

            # Leyenda de cuadrantes
            st.markdown(
                "<div style='font-size:0.78rem;color:#8892b0;padding:4px 0 12px 4px'>"
                "Los cuadrantes dividen la muestra según la mediana de cada variable. "
                "<span style='color:#39ff14'>Protegido</span> = alto liderazgo + alta satisfacción · "
                "<span style='color:#ff6b6b'>En riesgo</span> = bajo liderazgo + baja satisfacción."
                "</div>",
                unsafe_allow_html=True,
            )

        with col4:
            fig_lb = scatter_lider_burnout(df)
            st.plotly_chart(fig_lb, use_container_width=True, key="fig_lb")

            st.markdown(
                "<div style='font-size:0.78rem;color:#8892b0;padding:4px 0 12px 4px'>"
                "Una pendiente negativa (↘) confirma el efecto protector del liderazgo. "
                "El gradiente de color refleja la intensidad del Burnout individual."
                "</div>",
                unsafe_allow_html=True,
            )

        # Insights de liderazgo
        st.markdown("<p class='sub-title'>¿Qué significa esto?</p>", unsafe_allow_html=True)
        insights_lider = [
            ("El líder como regulador del clima",
             "El compromiso del líder no solo impacta resultados de negocio: "
             "es uno de los predictores más potentes del estado emocional del equipo. "
             "Equipos con líderes comprometidos reportan consistentemente menor Burnout."),
            ("Satisfacción: efecto directo",
             "La asociación positiva entre liderazgo y satisfacción sugiere que "
             "las políticas de desarrollo de líderes tienen un retorno directo "
             "en la experiencia subjetiva del trabajo, más allá del salario o las condiciones."),
            ("Recomendación organizacional",
             "Priorizar programas de fortalecimiento del liderazgo intermedio "
             "puede ser una de las intervenciones de mayor impacto para reducir "
             "el síndrome de desgaste identificado en la triada anterior."),
        ]
        for titulo, texto in insights_lider:
            st.markdown(
                f"<div class='insight-box'>"
                f"<div class='label'>{titulo}</div>"
                f"{texto}"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── Nota metodológica al pie ──────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<p style='color:#8892b0;font-size:0.75rem;text-align:center'>"
        "Correlación de Pearson · p-values no mostrados por simplicidad expositiva · "
        "n calculado por par (listwise deletion) · 2026"
        "</p>",
        unsafe_allow_html=True,
    )


# ── Bloque de ejecución directa (para pruebas aisladas) ──────
if __name__ == "__main__":
    import sys

    st.set_page_config(
        page_title="Acto 4 — Bienestar Laboral",
        layout="wide",
        page_icon="🔗",
    )

    # CSS base del dashboard principal (copiado para pruebas)
    st.markdown("""
    <style>
        .stApp { background-color: #0f1117; color: #ffffff; }
        section[data-testid="stSidebar"] { background-color: #1a1d2e; }
        .section-title {
            font-size: 1rem; font-weight: 700; color: #00f5ff;
            text-transform: uppercase; letter-spacing: 2px;
            border-bottom: 1px solid #00f5ff44; padding-bottom: 8px;
            margin-bottom: 16px;
        }
    </style>
    """, unsafe_allow_html=True)

    # Cargar datos (ajusta la ruta si es necesario)
    try:
        df = pd.read_excel("bienestar_laboral_limpio(1).xlsx")
        render_acto4(df)
    except FileNotFoundError:
        st.error(
            "⚠️ No se encontró 'bienestar_laboral_limpio(1).xlsx'. "
            "Asegúrate de que el archivo esté en el mismo directorio."
        )