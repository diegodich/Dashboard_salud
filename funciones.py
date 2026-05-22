import pandas as pd
import numpy as np
import plotly.express as px

# ── Cargar datos ──────────────────────────────────────────────

# ── Configuración ─────────────────────────────────────────────

# ── Grupos de variables ───────────────────────────────────────
vars_contexto = ['Zona_Vivienda', 'Estado_Civil', 'Numero_Hijos']
vars_socioeconomico = ['Nivel_Educativo', 'Estrato', 'Ingreso']
vars_laboral = ['Sector', 'Tamaño_Empresa', 'Tipo_Contrato']
vars_condiciones = ['Modalidad', 'Trabajo_Turnos', 'Horas_Semana']
vars_cargo = ['Tipo_Cargo', 'Años_Experiencia', 'Antiguedad_Cargo']
vars_realmente_numericas = ['Edad']

# ════════════════════════════════════════════════════════════════
# FUNCIONES (copiadas del notebook)
# ════════════════════════════════════════════════════════════════

def es_numerica(variable, df):
    return variable in vars_realmente_numericas

def plot_categorica(variable, df, titulo=None):
    conteo = (df[variable]
              .value_counts()
              .reset_index()
              .rename(columns={'index': variable, 'count': 'Frecuencia'}))
    fig = px.bar(
        conteo, x='Frecuencia', y=variable, orientation='h',
        text='Frecuencia', title=titulo or f'Distribución de {variable}',
        color='Frecuencia', color_continuous_scale='Blues', template='plotly_white'
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(showlegend=False, coloraxis_showscale=False,
                      yaxis={'categoryorder': 'total ascending'},
                      margin=dict(l=20, r=20, t=50, b=20), height=350)
    return fig

def plot_numerica(variable, df, titulo=None):
    fig = px.histogram(
        df, x=variable, nbins=20,
        title=titulo or f'Distribución de {variable}',
        color_discrete_sequence=['#3B82F6'], template='plotly_white', marginal='box'
    )
    fig.update_layout(bargap=0.05, margin=dict(l=20, r=20, t=50, b=20), height=350)
    return fig

def plot_horas_semana(df):
    bins = [0, 20, 30, 40, 48, 60, 100]
    labels = ['Menos de 20', '20-30', '31-40', '41-48', '49-60', 'Más de 60']
    conteo = pd.cut(df['Horas_Semana'], bins=bins, labels=labels)
    conteo = conteo.value_counts().reset_index()
    conteo.columns = ['Rango', 'Frecuencia']
    conteo = conteo.sort_values('Rango')
    fig = px.bar(
        conteo, x='Rango', y='Frecuencia', text='Frecuencia',
        title='Distribución de Horas Semanales de Trabajo',
        color='Frecuencia', color_continuous_scale='Blues', template='plotly_white'
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(showlegend=False, coloraxis_showscale=False,
                      margin=dict(l=20, r=20, t=50, b=20), height=350)
    return fig

def tabla_perfil_predominante(df):
    vars_cat = ['Sexo', 'Estado_Civil', 'Zona_Vivienda', 'Nivel_Educativo',
                'Estrato', 'Sector', 'Tamaño_Empresa', 'Tipo_Contrato',
                'Modalidad', 'Trabajo_Turnos', 'Tipo_Cargo', 'Ingreso',
                'Numero_Hijos', 'Años_Experiencia', 'Antiguedad_Cargo',
                'Horas_Semana', 'Horas_Traslado', 'Horas_Formacion', 'Personas_Cargo']
    vars_num = ['Edad']
    filas = []
    for var in vars_cat:
        if var in df.columns:
            moda = df[var].mode()[0]
            pct = (df[var] == moda).mean() * 100
            filas.append({'Variable': var, 'Valor predominante': moda,
                          '% de la muestra': f"{pct:.1f}%"})
    for var in vars_num:
        if var in df.columns:
            media = df[var].mean()
            filas.append({'Variable': var, 'Valor predominante': f"{media:.1f}",
                          '% de la muestra': '(media)'})
    return pd.DataFrame(filas)