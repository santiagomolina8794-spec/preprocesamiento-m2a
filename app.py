# ============================================================
# GUÍA PRÁCTICA 2 - PREPROCESAMIENTO DE DATOS (versión Streamlit)
# Proyecto: Detección de indicios de deterioro cognitivo leve
# mediante agente de conversación de voz (WAIS-ACE_R-STAI-BDI-ALEXA)
# ============================================================
# Cómo correr:
#   pip install streamlit pandas numpy matplotlib seaborn openpyxl
#   
# ============================================================

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

st.set_page_config(page_title="Preprocesamiento M2A", layout="wide")
st.title("🧠 Preprocesamiento de Datos - Deterioro Cognitivo Leve")
st.caption("WAIS · ACE-R · STAI · BDI · ALEXA")

# ------------------------------------------------------------
# CELDA 2: Cargar la base de datos
# ------------------------------------------------------------
st.header("1. Cargar base de datos")

archivo = st.file_uploader("Sube el Excel (BASE_PARA_ANALISIS-M2A_con_diccionario.xlsx)", type=["xlsx"])
hoja = st.text_input("Nombre de la hoja", value="RESUL-DP-WAIS-ACER-STAY-BDI-ALE")

if archivo is None:
    st.info("⬆️ Sube el archivo Excel para comenzar.")
    st.stop()

try:
    df_original = pd.read_excel(archivo, sheet_name=hoja)
except Exception as e:
    st.error(f"No se pudo leer la hoja '{hoja}'. Revisa el nombre exacto de la pestaña. Error: {e}")
    st.stop()

st.success(f"Dimensiones originales: {df_original.shape}")
st.dataframe(df_original.head())

# ------------------------------------------------------------
# CELDA 3: Diccionario de datos - selección y renombrado
# ------------------------------------------------------------
st.header("2. Selección y renombrado de columnas clave")

diccionario_columnas = {
    "ESTADO": "ESTADO",
    "EDAD": "EDAD",
    "2.- profesion": "PROFESION",
    "6.- Sexo": "SEXO",
    "7.- Estado civil": "EST_CIVIL",
    "9.- Lateralidad": "LATERALIDAD",
    "8.- Años de estudio": "ANIOS_ESTUDIO",
    "TOTAL WAIS": "WAIS",
    "RESULTADO A-CER": "ACE_R",
    "TOTAL A-E": "STAI_E",
    "TOTAL A-R": "STAI_R",
    "TOTAL BDI": "BDI",
    "CLASIFICACION ITEMS POR BDI": "BDI_CLAS",
    "PUNTUACION ALEXA DIRECTA: 0a2/16": "ALEXA_DIR",
    "PUNTUACION ALEXA INDIRECTA:0-2/16": "ALEXA_INDIR",
    "TOTAL ALEXA-DIRECTA-INDIRECTA": "ALEXA_TOTAL",
    "TOTAL ALEXA-CODA COLORES/8": "ALEXA_COLORES",
}

faltantes = [c for c in diccionario_columnas if c not in df_original.columns]
if faltantes:
    st.error(f"Estas columnas no están en el Excel (revisa nombres exactos): {faltantes}")
    st.stop()

df = df_original[list(diccionario_columnas.keys())].rename(columns=diccionario_columnas)
st.success(f"Dimensiones tras seleccionar variables clave: {df.shape}")
st.dataframe(df.head())

st.download_button(
    "⬇️ Descargar data_transformada.csv",
    df.to_csv(index=False).encode("utf-8"),
    file_name="data_transformada.csv",
    mime="text/csv",
)

# ------------------------------------------------------------
# CELDA 5: Exploración inicial
# ------------------------------------------------------------
st.header("3. Exploración inicial")

with st.expander("Ver exploración completa (15 comandos)"):
    st.write("**Últimas filas:**")
    st.dataframe(df.tail())

    st.write("**Información general:**")
    buf = io.StringIO()
    df.info(buf=buf)
    st.text(buf.getvalue())

    st.write("**Estadísticas descriptivas:**")
    st.dataframe(df.describe())

    st.write("**Tipos de datos:**")
    st.dataframe(df.dtypes.astype(str).rename("tipo"))

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Valores únicos en SEXO:**", df["SEXO"].unique())
        st.write("**Conteo por ESTADO:**")
        st.dataframe(df["ESTADO"].value_counts())
    with c2:
        st.write("**Valores únicos en EST_CIVIL:**", df["EST_CIVIL"].unique())
        st.write("**Conteo clasificación BDI:**")
        st.dataframe(df["BDI_CLAS"].value_counts())

    st.write("**Promedio de EDAD:**", round(df["EDAD"].mean(), 2))
    st.write("**Rango WAIS (min-max):**", df["WAIS"].min(), "-", df["WAIS"].max())
    st.write("**Duplicados en la base:**", df.duplicated().sum())

    st.write("**Correlación WAIS, ACE_R, BDI, STAI_E:**")
    st.dataframe(df[["WAIS", "ACE_R", "BDI", "STAI_E"]].corr())

# ------------------------------------------------------------
# CELDA 6: Valores faltantes
# ------------------------------------------------------------
st.header("4. Valores faltantes")

nulos = df.isnull().sum()
pct_nulos = (nulos / len(df) * 100).round(2)
tabla_nulos = pd.DataFrame({"nulos": nulos, "% nulos": pct_nulos})
st.dataframe(tabla_nulos)

# ------------------------------------------------------------
# CELDA 7: Borrar filas vacías (respaldo)
# ------------------------------------------------------------
df_sin_nulos = df.dropna(axis=0, how="all")
st.caption(f"Dimensiones tras borrar filas completamente vacías: {df_sin_nulos.shape}")

# ------------------------------------------------------------
# CELDA 8: Reemplazar valores faltantes
# ------------------------------------------------------------
st.header("5. Limpieza: relleno de valores faltantes")

df_limpio = df.copy()

columnas_numericas = ["EDAD", "WAIS", "ACE_R", "STAI_E", "STAI_R", "BDI",
                       "ALEXA_DIR", "ALEXA_INDIR", "ALEXA_TOTAL", "ALEXA_COLORES"]
for col in columnas_numericas:
    df_limpio[col] = df_limpio[col].fillna(df_limpio[col].mean())

columnas_categoricas = ["ESTADO", "PROFESION", "SEXO", "EST_CIVIL",
                         "LATERALIDAD", "ANIOS_ESTUDIO", "BDI_CLAS"]
for col in columnas_categoricas:
    df_limpio[col] = df_limpio[col].fillna("Desconocido")

st.success("Nulos restantes después de rellenar: " + str(df_limpio.isnull().sum().sum()))

# ------------------------------------------------------------
# CELDA 9: Variables dummy
# ------------------------------------------------------------
st.header("6. Variables dummy")

columnas_para_dummy = ["SEXO", "EST_CIVIL", "LATERALIDAD", "ANIOS_ESTUDIO", "BDI_CLAS"]
dummies = pd.get_dummies(df_limpio[columnas_para_dummy], drop_first=False)
df_final = pd.concat([df_limpio, dummies], axis=1)

st.dataframe(df_final.head(3))

# ------------------------------------------------------------
# CELDA 10: Verificación final + descarga
# ------------------------------------------------------------
st.header("7. Base final preprocesada")

st.write(f"Dimensiones finales: {df_final.shape}")
st.download_button(
    "⬇️ Descargar data_preprocesada_final.csv",
    df_final.to_csv(index=False).encode("utf-8"),
    file_name="data_preprocesada_final.csv",
    mime="text/csv",
)

# ------------------------------------------------------------
# CELDA 11 y 12: Funciones de gráficos + generación (25 gráficos)
# ------------------------------------------------------------
st.header("8. Gráficos exploratorios (25 con % de valor)")


def grafico_barras_porcentaje(data, columna, titulo=None):
    conteo = data[columna].value_counts()
    porcentaje = (conteo / conteo.sum() * 100).round(1)
    fig, ax = plt.subplots()
    sns.barplot(x=conteo.index.astype(str), y=conteo.values, palette="viridis", ax=ax)
    for i, v in enumerate(conteo.values):
        ax.text(i, v, f"{porcentaje.values[i]}%", ha="center", va="bottom")
    ax.set_title(titulo or f"Distribución de {columna}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def grafico_pie_porcentaje(data, columna, titulo=None):
    conteo = data[columna].value_counts()
    fig, ax = plt.subplots()
    ax.pie(conteo.values, labels=conteo.index.astype(str), autopct="%1.1f%%", startangle=90)
    ax.set_title(titulo or f"Proporción de {columna}")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def histograma_con_porcentaje(data, columna, bins=10, titulo=None):
    fig, ax = plt.subplots()
    valores = data[columna].dropna()
    pesos = np.ones_like(valores) / len(valores) * 100
    ax.hist(valores, bins=bins, weights=pesos, color="steelblue", edgecolor="black")
    ax.set_title(titulo or f"Histograma de {columna} (%)")
    ax.set_xlabel(columna)
    ax.set_ylabel("Porcentaje (%)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def boxplot_variable(data, columna, titulo=None):
    fig, ax = plt.subplots()
    sns.boxplot(y=data[columna], color="lightcoral", ax=ax)
    ax.set_title(titulo or f"Boxplot de {columna}")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def barras_promedio_por_categoria(data, col_cat, col_num, titulo=None):
    fig, ax = plt.subplots()
    promedio = data.groupby(col_cat)[col_num].mean()
    porcentaje_relativo = (promedio / promedio.sum() * 100).round(1)
    sns.barplot(x=promedio.index.astype(str), y=promedio.values, palette="mako", ax=ax)
    for i, v in enumerate(promedio.values):
        ax.text(i, v, f"{porcentaje_relativo.values[i]}%", ha="center", va="bottom")
    ax.set_title(titulo or f"Promedio de {col_num} por {col_cat}")
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


mostrar_graficos = st.checkbox("Generar los 25 gráficos", value=False)

if mostrar_graficos:
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Barras %", "Pasteles %", "Histogramas %", "Boxplots", "Cruces categoría x numérica"]
    )

    with tab1:
        col1, col2 = st.columns(2)
        variables_barras = ["SEXO", "EST_CIVIL", "LATERALIDAD", "ANIOS_ESTUDIO", "BDI_CLAS"]
        for i, v in enumerate(variables_barras):
            with (col1 if i % 2 == 0 else col2):
                grafico_barras_porcentaje(df_final, v)

    with tab2:
        col1, col2 = st.columns(2)
        for i, v in enumerate(variables_barras):
            with (col1 if i % 2 == 0 else col2):
                grafico_pie_porcentaje(df_final, v)

    with tab3:
        col1, col2 = st.columns(2)
        variables_hist = ["EDAD", "WAIS", "ACE_R", "STAI_E", "STAI_R", "BDI", "ALEXA_TOTAL", "ALEXA_COLORES"]
        for i, v in enumerate(variables_hist):
            with (col1 if i % 2 == 0 else col2):
                histograma_con_porcentaje(df_final, v)

    with tab4:
        col1, col2 = st.columns(2)
        variables_box = ["WAIS", "ACE_R", "BDI", "ALEXA_TOTAL"]
        for i, v in enumerate(variables_box):
            with (col1 if i % 2 == 0 else col2):
                boxplot_variable(df_final, v)

    with tab5:
        barras_promedio_por_categoria(df_final, "SEXO", "WAIS")
        barras_promedio_por_categoria(df_final, "SEXO", "BDI")
        barras_promedio_por_categoria(df_final, "BDI_CLAS", "ACE_R")

    st.success("Total de gráficos generados: 25")

# ------------------------------------------------------------
# CELDA 13: Mapa de calor de correlaciones
# ------------------------------------------------------------
st.header("9. Mapa de calor de correlaciones")

if st.checkbox("Generar mapa de calor", value=False):
    variables_correlacion = ["EDAD", "WAIS", "ACE_R", "STAI_E", "STAI_R", "BDI",
                              "ALEXA_DIR", "ALEXA_INDIR", "ALEXA_TOTAL", "ALEXA_COLORES"]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df_final[variables_correlacion].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Mapa de calor - Correlación entre variables cognitivas y emocionales")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)