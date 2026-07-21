"""Dashboard interactivo para GameScout con Streamlit y visualizaciones Plotly.

Lee los datos persistidos de productos y categorías desde SQLite utilizando
SQLModel, aplica filtros interactivos en cascada, ejecuta cálculos
descriptivos acelerados con Numba (JIT) y muestra un benchmark comparativo de
rendimiento en tiempo de ejecución.
"""

import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlmodel import Session, select

# Asegurar que el directorio raíz está en sys.path para importaciones
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from app.stats import category_stats, price_zscores, price_zscores_pure  # noqa: E402
from gamescout.db import get_engine  # noqa: E402
from gamescout.models import Product, ProductType  # noqa: E402

# Configuración de página
st.set_page_config(
    page_title="GameScout Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_data_from_db() -> pd.DataFrame:
    """Carga los productos y categorías de la base de datos a un DataFrame de Pandas.

    Returns:
        pd.DataFrame: DataFrame de productos con su tipo asociado.
    """
    engine = get_engine()
    with Session(engine) as session:
        statement = select(Product, ProductType).join(ProductType, isouter=True)
        results = session.exec(statement).all()

        data = []
        for prod, ptype in results:
            data.append(
                {
                    "id": prod.id,
                    "product_id": prod.product_id,
                    "title": prod.title,
                    "price_eur": prod.price_eur,
                    "scraped_at": prod.scraped_at,
                    "type_id": prod.type_id if prod.type_id is not None else -1,
                    "type_name": ptype.name if ptype else "Sin tipo",
                }
            )
        return pd.DataFrame(data)


def run_performance_benchmark(
    prices: np.ndarray, type_ids: np.ndarray
) -> Tuple[float, float, float]:
    """Ejecuta un benchmark comparando JIT (Numba) con Python puro.

    Args:
        prices: Arreglo de precios.
        type_ids: Arreglo de IDs de tipo correspondientes.

    Returns:
        Tuple[float, float, float]:
            - Tiempo promedio de la versión Python puro en ms.
            - Tiempo promedio de la versión Numba JIT en ms.
            - Factor de aceleración (Speedup).
    """
    # Warm-up de JIT compilation para asegurar una medición justa
    dummy_prices = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    dummy_types = np.array([1, 1, 2], dtype=np.int64)
    _ = price_zscores(dummy_prices, dummy_types)

    runs = 100

    # Python puro
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = price_zscores_pure(prices, type_ids)
    t_pure = (time.perf_counter() - t0) / runs

    # Numba JIT
    t1 = time.perf_counter()
    for _ in range(runs):
        _ = price_zscores(prices, type_ids)
    t_numba = (time.perf_counter() - t1) / runs

    speedup = t_pure / t_numba if t_numba > 0 else 1.0
    return t_pure * 1000.0, t_numba * 1000.0, speedup


# --- Carga de datos inicial ---
df_all = load_data_from_db()

if df_all.empty:
    st.warning("No se encontraron datos en la base de datos gamescout.db.")
    st.stop()

# --- Pre-cálculo de Z-scores en todo el catálogo (JIT) ---
prices_full_arr = df_all["price_eur"].to_numpy(dtype=np.float64)
type_ids_full_arr = df_all["type_id"].to_numpy(dtype=np.int64)
df_all["z_score"] = price_zscores(prices_full_arr, type_ids_full_arr)

# --- Título principal ---
st.markdown(
    """
    <div style="text-align: center; padding-top: 1rem; margin-bottom: 2rem;">
        <h1 style="font-size: 3rem; font-weight: 800; color: #000000;
                   margin-bottom: 0.2rem;">
            GameScout <span style="font-style: italic; font-weight: 300;
                                   color: #0284C7;">Dashboard</span>
        </h1>
        <p style="font-size: 1.2rem; color: #475569; font-weight: 500;">
            Gestiona el catálogo de videojuegos y estadísticas con una
            interfaz elegante y de alto contraste
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: Filtros en cascada ---
st.sidebar.header("Filtros de Catálogo")

# Filtro 1: Selección de Tipo de Producto
all_types = sorted(df_all["type_name"].unique())
selected_types = st.sidebar.multiselect(
    "Tipos de producto",
    options=all_types,
    default=[],
    help="Selecciona uno o más tipos de producto. Si está vacío, se muestran todos.",
)

# Filtro 2: Rango de precios calculado dinámicamente
min_db_price = float(df_all["price_eur"].min())
max_db_price = float(df_all["price_eur"].max())
price_range = st.sidebar.slider(
    "Rango de precio (€)",
    min_value=min_db_price,
    max_value=max_db_price,
    value=(min_db_price, max_db_price),
    step=0.5,
    format="%.2f €",
)

# Filtro 3: Búsqueda por título
search_query = st.sidebar.text_input(
    "Buscar por título",
    value="",
    placeholder="Ej: nintendo, Zelda, Mario...",
)

# Sidebar: Configuración de Outliers
st.sidebar.markdown("---")
st.sidebar.header("Detección de Anomalías")
outliers_threshold = st.sidebar.slider(
    "Umbral de |Z-score|",
    min_value=0.5,
    max_value=5.0,
    value=2.0,
    step=0.1,
    help=(
        "Productos con un |Z-score| mayor a este umbral serán clasificados "
        "como anomalías u ofertas."
    ),
)

# --- Aplicar Filtros en Cascada ---
df_filtered = df_all.copy()

if selected_types:
    df_filtered = df_filtered[df_filtered["type_name"].isin(selected_types)]

df_filtered = df_filtered[
    (df_filtered["price_eur"] >= price_range[0]) & (df_filtered["price_eur"] <= price_range[1])
]

if search_query:
    df_filtered = df_filtered[df_filtered["title"].str.contains(search_query, case=False, na=False)]

# --- Layout principal: Pestañas ---
tab_visuals, tab_stats, tab_benchmark = st.tabs(
    ["Catálogo y Gráficos", "Estadísticas & Anomalías", "Rendimiento Numba JIT"]
)

# ================= TAB 1: Visualizaciones y Catálogo =================
with tab_visuals:
    # Métricas clave en la parte superior
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Total Productos (Filtro)", len(df_filtered))
    with m2:
        avg_p = df_filtered["price_eur"].mean() if not df_filtered.empty else 0.0
        st.metric("Precio Promedio (Filtro)", f"{avg_p:.2f} €")
    with m3:
        max_p = df_filtered["price_eur"].max() if not df_filtered.empty else 0.0
        st.metric("Precio Máximo (Filtro)", f"{max_p:.2f} €")

    st.markdown("---")

    if df_filtered.empty:
        st.info("No hay productos que coincidan con los filtros seleccionados.")
    else:
        # Gráficos en columnas
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            # 1. Gráfico de barras horizontales: Top 10 más caros
            top_10 = df_filtered.sort_values(by="price_eur", ascending=False).head(10)
            # Ordenar ascendente para que Plotly los dibuje de más caro a
            # más barato de arriba a abajo
            top_10_sorted = top_10.sort_values(by="price_eur", ascending=True)

            fig_bar = px.bar(
                top_10_sorted,
                x="price_eur",
                y="title",
                orientation="h",
                title="Top 10 Productos Más Caros",
                labels={"price_eur": "Precio (€)", "title": "Título del Producto"},
            )
            fig_bar.update_traces(
                marker_color="#BAE6FD",  # Pastel Celeste
                marker_line_color="#0284C7",
                marker_line_width=1.5,
            )
            fig_bar.update_layout(
                yaxis={"categoryorder": "trace"},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Plus Jakarta Sans", size=14, color="#000000"),
                title_font=dict(family="Plus Jakarta Sans", size=24, color="#000000"),
            )
            fig_bar.update_xaxes(
                showgrid=True,
                gridcolor="#E2E8F0",
                tickfont=dict(size=14, color="#000000"),
                title_font=dict(size=14, color="#000000"),
            )
            fig_bar.update_yaxes(
                showgrid=False,
                tickfont=dict(size=14, color="#000000"),
                title_font=dict(size=14, color="#000000"),
            )
            st.plotly_chart(fig_bar, width="stretch")

        with col_g2:
            # 2. Histograma de distribución de precios
            fig_hist = px.histogram(
                df_filtered,
                x="price_eur",
                nbins=20,
                title="Distribución de Precios",
                labels={"price_eur": "Precio (€)"},
            )
            fig_hist.update_traces(
                marker_color="#BBF7D0",  # Pastel Green
                marker_line_color="#16A34A",
                marker_line_width=1.5,
            )
            fig_hist.update_layout(
                yaxis_title="Cantidad de Productos",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Plus Jakarta Sans", size=14, color="#000000"),
                title_font=dict(family="Plus Jakarta Sans", size=24, color="#000000"),
            )
            fig_hist.update_xaxes(
                showgrid=True,
                gridcolor="#E2E8F0",
                tickfont=dict(size=14, color="#000000"),
                title_font=dict(size=14, color="#000000"),
            )
            fig_hist.update_yaxes(
                showgrid=True,
                gridcolor="#E2E8F0",
                tickfont=dict(size=14, color="#000000"),
                title_font=dict(size=14, color="#000000"),
            )
            st.plotly_chart(fig_hist, width="stretch")

        # 3. Precio promedio por tipo de producto (Debajo en ancho completo)
        st.markdown("### Precio Promedio por Tipo de Producto")
        df_avg_by_type = df_filtered.groupby("type_name")["price_eur"].mean().reset_index()
        df_avg_by_type = df_avg_by_type.sort_values(by="price_eur", ascending=False)

        fig_avg = px.bar(
            df_avg_by_type,
            x="type_name",
            y="price_eur",
            title="Precio Promedio por Categoría",
            labels={"type_name": "Tipo de Producto", "price_eur": "Precio Promedio (€)"},
        )
        fig_avg.update_traces(
            marker_color="#FFEDD5",  # Pastel Orange
            marker_line_color="#EA580C",
            marker_line_width=1.5,
        )
        fig_avg.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans", size=14, color="#000000"),
            title_font=dict(family="Plus Jakarta Sans", size=24, color="#000000"),
        )
        fig_avg.update_xaxes(
            showgrid=False,
            tickfont=dict(size=14, color="#000000"),
            title_font=dict(size=14, color="#000000"),
        )
        fig_avg.update_yaxes(
            showgrid=True,
            gridcolor="#E2E8F0",
            tickfont=dict(size=14, color="#000000"),
            title_font=dict(size=14, color="#000000"),
        )
        st.plotly_chart(fig_avg, width="stretch")

        # Tabla interactiva
        st.markdown("### Listado de Productos Filtrados")
        df_display = df_filtered[["product_id", "title", "type_name", "price_eur"]].copy()
        df_display.columns = ["ID Producto", "Título", "Tipo", "Precio"]
        df_display["Precio"] = df_display["Precio"].map(lambda x: f"{x:.2f} €")
        st.dataframe(df_display, width="stretch", hide_index=True)


# ================= TAB 2: Estadísticas & Outliers =================
with tab_stats:
    st.markdown("### Estadísticas Descriptivas por Categoría (Numba JIT)")
    st.markdown(
        "Esta tabla resume los datos estadísticos clave de cada categoría utilizando el cálculo "
        "acelerado con `@numba.njit` sobre los datos del catálogo completo."
    )

    # Ejecutar category_stats usando arrays completos
    u_ids, counts, mins, maxs, means, stds = category_stats(prices_full_arr, type_ids_full_arr)

    # Mapeo de IDs de categoría a nombres de categoría reales
    id_to_name = df_all.set_index("type_id")["type_name"].to_dict()
    id_to_name[-1] = "Sin tipo"

    df_cat_stats = pd.DataFrame(
        {
            "Tipo de Producto": [id_to_name.get(uid, f"Tipo {uid}") for uid in u_ids],
            "Cantidad": counts,
            "Mínimo": mins,
            "Máximo": maxs,
            "Promedio": means,
            "Desviación Estándar": stds,
        }
    )

    # Formatear columnas numéricas
    df_cat_stats["Mínimo"] = df_cat_stats["Mínimo"].map(lambda x: f"{x:.2f} €")
    df_cat_stats["Máximo"] = df_cat_stats["Máximo"].map(lambda x: f"{x:.2f} €")
    df_cat_stats["Promedio"] = df_cat_stats["Promedio"].map(lambda x: f"{x:.2f} €")
    df_cat_stats["Desviación Estándar"] = df_cat_stats["Desviación Estándar"].map(
        lambda x: f"{x:.2f} €"
    )

    st.dataframe(df_cat_stats, width="stretch", hide_index=True)

    st.markdown("---")

    # Sección de Outliers / Ofertas
    st.markdown(f"### Detección de Outliers y Ofertas (|Z-score| > {outliers_threshold:.1f})")
    st.markdown(
        "Los outliers corresponden a productos cuyos precios se desvían de forma significativa "
        "del precio medio de su categoría. Un Z-score positivo indica que es un precio "
        "atípicamente alto, mientras que un Z-score negativo sugiere una posible oferta."
    )

    # Filtrar outliers de los productos actualmente filtrados en la sidebar
    df_outliers = df_filtered[df_filtered["z_score"].abs() > outliers_threshold].copy()

    if df_outliers.empty:
        st.success(
            "No se detectaron outliers o anomalías de precio en la selección "
            "actual con el umbral especificado."
        )
    else:
        # Clasificar en "Oferta" o "Caro" para mayor utilidad visual
        df_outliers["Clasificación"] = df_outliers["z_score"].map(
            lambda z: "Precio Alto" if z > 0 else "Oferta / Económico"
        )

        df_outliers_display = df_outliers[
            ["product_id", "title", "type_name", "price_eur", "z_score", "Clasificación"]
        ].copy()
        df_outliers_display.columns = [
            "ID Producto",
            "Título",
            "Tipo",
            "Precio",
            "Z-score",
            "Clasificación",
        ]
        df_outliers_display["Precio"] = df_outliers_display["Precio"].map(lambda x: f"{x:.2f} €")
        df_outliers_display["Z-score"] = df_outliers_display["Z-score"].map(lambda x: f"{x:+.4f}")

        st.dataframe(df_outliers_display, width="stretch", hide_index=True)


# ================= TAB 3: Benchmark de Rendimiento =================
with tab_benchmark:
    st.markdown("### Benchmark de Rendimiento: Python Puro vs Numba JIT")
    st.markdown(
        "A continuación se realiza una prueba de rendimiento ejecutando la función "
        "`price_zscores` en Python puro y la versión acelerada por Numba "
        "sobre el arreglo de precios del catálogo de la base de datos."
    )

    # Botón para ejecutar o refrescar el benchmark
    run_bench = st.button("Ejecutar Benchmark de Rendimiento")

    if run_bench or "bench_results" not in st.session_state:
        with st.spinner("Ejecutando mediciones comparativas de rendimiento..."):
            t_pure, t_numba, speedup = run_performance_benchmark(prices_full_arr, type_ids_full_arr)
            st.session_state["bench_results"] = {
                "t_pure": t_pure,
                "t_numba": t_numba,
                "speedup": speedup,
            }

    bench = st.session_state["bench_results"]

    # Mostrar métricas comparativas
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            label="Python Puro (Promedio)",
            value=f"{bench['t_pure']:.4f} ms",
        )
    with c2:
        st.metric(
            label="Numba JIT (Promedio)",
            value=f"{bench['t_numba']:.4f} ms",
            delta=f"-{(bench['t_pure'] - bench['t_numba']):.4f} ms (Más Rápido)",
            delta_color="normal",
        )
    with c3:
        st.metric(
            label="Factor de Aceleración (Speedup)",
            value=f"{bench['speedup']:.1f}x",
        )

    # Explicación del warm-up
    st.info(
        "**Nota sobre la comparación:** Se descartó el tiempo de compilación "
        "inicial de JIT ('warm-up') realizando una llamada previa a la medición. "
        "El benchmark evalúa el rendimiento de ejecución pura en memoria de "
        f"{len(prices_full_arr)} elementos repetido sobre 100 iteraciones."
    )

    # Información técnica interactiva en un panel
    st.markdown("---")
    st.markdown("#### Detalle Técnico del Entorno")
    st.json(
        {
            "Plataforma": sys.platform,
            "Python Version": sys.version.split(" ")[0],
            "Tamaño del Arreglo Evaluado": len(prices_full_arr),
            "Numba JIT Activado": True,
            "Función Evaluada": "price_zscores",
        }
    )
