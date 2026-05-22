import plotly.express as px
from funcionesgab import generar_raincloud_por_categoria


def generar_boxplots_tipo_cargo(df_limpio):

    variables_a_comparar = [
        'BIENESTAR',
        'BURNOUT',
        'SATISFACCION'
    ]

    figuras = {}

    for var in variables_a_comparar:

        fig = generar_raincloud_por_categoria(
            df_limpio,
            'Tipo_Cargo',
            var,
            title=f'{var} por Tipo de Cargo',
            color_sequence=px.colors.qualitative.Pastel,
            height=400
        )

        figuras[var] = fig

    return figuras


def generar_boxplots_sector(df_limpio):

    variables_a_comparar_sector = [
        'DESGASTE',
        'BIENESTAR',
        'SATISFACCION',
        'BURNOUT'
    ]

    figuras = {}

    for var in variables_a_comparar_sector:

        fig = generar_raincloud_por_categoria(
            df_limpio,
            'Sector',
            var,
            title=f'{var} por Sector',
            color_sequence=px.colors.qualitative.Set2,
            height=400
        )

        figuras[var] = fig

    return figuras


def generar_boxplots_modalidad(df_limpio):

    variables_a_comparar_modalidad = [
        'CONF_TRAB_FAM',
        'BIENESTAR',
        'SATISFACCION',
        'BURNOUT'
    ]

    figuras = {}

    for var in variables_a_comparar_modalidad:

        fig = generar_raincloud_por_categoria(
            df_limpio,
            'Modalidad',
            var,
            title=f'{var} por Modalidad de Trabajo',
            color_sequence=px.colors.qualitative.D3,
            height=400
        )

        figuras[var] = fig

    return figuras