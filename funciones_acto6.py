import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
import re

def ejecutar_clustering(df_limpio):
    dimensiones_psicosociales_clustering = [
        'CTRL', 'PRESION_TIEMPO', 'COMPROMISO_LIDER', 'APOYO_COMP',
        'CLARIDAD_ROL', 'CONFLICTO_ROL', 'GESTION_CAMBIO', 'SALUD_MENTAL_ORG',
        'SATISFACCION', 'INTENCION_RETIRO', 'CONF_FAM_TRAB', 'CONF_TRAB_FAM',
        'BURNOUT', 'BIENESTAR', 'SOMATIZACION', 'DESGASTE'
    ]
    X = df_limpio[dimensiones_psicosociales_clustering]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
    fig_codo, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(1, 11), wcss, marker='o', linestyle='--')
    ax.set_title('Método del Codo para K-Means')
    ax.set_xlabel('Número de Clusters (K)')
    ax.set_ylabel('WCSS (Suma de Cuadrados Intra-Cluster)')
    ax.grid(True)
    k = 3
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df_limpio['Cluster'] = clusters.astype(str)
    cluster_means = df_limpio.groupby('Cluster')[dimensiones_psicosociales_clustering].mean()
    cluster_means_descalados = scaler.inverse_transform(
        StandardScaler().fit_transform(cluster_means)
    )
    cluster_means_descalados_df = pd.DataFrame(
        cluster_means_descalados,
        columns=dimensiones_psicosociales_clustering,
        index=cluster_means.index
    )
    fig_heatmap, ax_heat = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        cluster_means_descalados_df.transpose(),
        annot=True,
        cmap='viridis',
        fmt='.2f',
        linewidths=.5,
        cbar_kws={'label': 'Valor Medio de la Dimensión'},
        ax=ax_heat
    )
    ax_heat.set_title('Heatmap de las Medias de las Dimensiones por Cluster')
    ax_heat.set_xlabel('Cluster')
    ax_heat.set_ylabel('Dimensión Psicosocial')
    df_radar = cluster_means_descalados_df.reset_index()
    df_radar['Cluster'] = df_radar['Cluster'].astype(str)
    scaler_radar = MinMaxScaler()
    df_radar_scaled = df_radar.copy()
    df_radar_scaled[dimensiones_psicosociales_clustering] = scaler_radar.fit_transform(
        df_radar[dimensiones_psicosociales_clustering]
    )
    fig_radar = go.Figure()
    for i in range(k):
        fig_radar.add_trace(go.Scatterpolar(
            r=df_radar_scaled.loc[i, dimensiones_psicosociales_clustering].values,
            theta=dimensiones_psicosociales_clustering,
            fill='toself',
            name=f'Cluster {i}'
        ))
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        title='Perfiles de Clusters (Radar Chart - Dimensiones Normalizadas)'
    )
    descripciones = {
        '0': 'Perfil equilibrado: moderado compromiso, claridad de rol y apoyo, con niveles intermedios de estrés y retiro.',
        '1': 'Perfil de alto desgaste: burnout, somatización, conflicto trabajo-familia e intención de retiro elevados; baja satisfacción y bienestar.',
        '2': 'Perfil resiliente: altos niveles de compromiso, salud mental organizacional y gestión del cambio, con menor desgaste e intención de retiro.'
    }
    return {
        'df_limpio': df_limpio,
        'fig_codo': fig_codo,
        'cluster_means': cluster_means_descalados_df,
        'fig_heatmap': fig_heatmap,
        'fig_radar': fig_radar,
        'descripciones': descripciones,
        'dimensiones': dimensiones_psicosociales_clustering
    }

def analizar_socio_demograficos_por_cluster(df, vars_sociodemograficas):
    resultados = {}
    # Excluir variables que terminan en número (p.ej. CT1, pt2, cl3),
    # pero permitir la variable agregada 'CT' si existe.
    vars_filtradas = []
    for v in vars_sociodemograficas:
        if v.upper() == 'CT':
            vars_filtradas.append(v)
            continue
        # Si el nombre termina en dígito(s), ignorar (asumimos ítems como CT1, PT2, CL3...)
        if re.search(r"\d+$", v):
            continue
        vars_filtradas.append(v)

    for var in vars_filtradas:
        if var in df.columns:
            conteo_por_cluster = (
                df.groupby('Cluster')[var]
                .value_counts(normalize=True)
                .unstack(fill_value=0)
            )
            tabla = conteo_por_cluster.mul(100).round(1)
            if df[var].dtype == 'object' or df[var].nunique() < 10:
                fig = px.bar(
                    df.groupby(['Cluster', var]).size().reset_index(name='count'),
                    x='Cluster',
                    y='count',
                    color=var,
                    title=f'Distribución de {var} por Cluster',
                    barmode='group',
                    template='plotly_white',
                    height=400
                )
            else:
                fig = px.box(
                    df,
                    x='Cluster',
                    y=var,
                    title=f'Distribución de {var} por Cluster (Boxplot)',
                    template='plotly_white',
                    height=400
                )
            resultados[var] = {
                'tabla': tabla,
                'figura': fig
            }
    return resultados