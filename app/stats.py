"""Módulo de cálculo de estadísticas acelerado con Numba.

Provee funciones aceleradas con JIT para el cálculo de estadísticas agrupadas
por tipo de producto y el cálculo de Z-scores sobre precios. También incluye
una versión de referencia en Python puro sin decoración JIT para su uso en
pruebas de rendimiento y benchmarks.
"""

import math
from typing import Tuple

import numba
import numpy as np


@numba.njit
def category_stats(
    prices: np.ndarray, type_ids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcula estadísticas descriptivas de los precios agrupados por categoría.

    Esta función está acelerada por Numba con JIT. Recorre los arreglos de entrada
    a mano con bucles tradicionales sin utilizar operaciones vectorizadas de alto
    nivel de NumPy ni agrupaciones de Pandas.

    Args:
        prices: Arreglo unidimensional de NumPy (float64) con los precios de los productos.
        type_ids: Arreglo unidimensional de NumPy (int64) con los IDs de categoría.

    Returns:
        Una tupla con seis arreglos unidimensionales de NumPy:
            - unique_ids: IDs únicos de categoría encontrados (int64).
            - counts: Cantidad de productos en cada categoría (int64).
            - mins: Precio mínimo por categoría (float64).
            - maxs: Precio máximo por categoría (float64).
            - means: Precio promedio por categoría (float64).
            - stds: Desviación estándar de los precios por categoría (float64).
    """
    n = len(prices)
    # Crear un arreglo temporal para almacenar IDs únicos de categoría
    unique_arr = np.empty(n, dtype=np.int64)
    num_unique = 0
    for i in range(n):
        val = type_ids[i]
        found = False
        for j in range(num_unique):
            if unique_arr[j] == val:
                found = True
                break
        if not found:
            unique_arr[num_unique] = val
            num_unique += 1

    unique_ids = unique_arr[:num_unique]

    counts = np.zeros(num_unique, dtype=np.int64)
    mins = np.empty(num_unique, dtype=np.float64)
    maxs = np.empty(num_unique, dtype=np.float64)
    means = np.zeros(num_unique, dtype=np.float64)
    stds = np.zeros(num_unique, dtype=np.float64)

    for i in range(num_unique):
        mins[i] = np.inf
        maxs[i] = -np.inf

    # Primera pasada: contar, acumular sumas, calcular min y max
    for i in range(n):
        val = type_ids[i]
        price = prices[i]
        idx = -1
        for j in range(num_unique):
            if unique_ids[j] == val:
                idx = j
                break
        if idx != -1:
            counts[idx] += 1
            if price < mins[idx]:
                mins[idx] = price
            if price > maxs[idx]:
                maxs[idx] = price
            means[idx] += price

    # Calcular promedios
    for i in range(num_unique):
        if counts[i] > 0:
            means[i] /= counts[i]
        else:
            mins[i] = 0.0
            maxs[i] = 0.0

    # Segunda pasada: calcular varianza (suma de cuadrados de diferencias)
    for i in range(n):
        val = type_ids[i]
        price = prices[i]
        idx = -1
        for j in range(num_unique):
            if unique_ids[j] == val:
                idx = j
                break
        if idx != -1:
            stds[idx] += (price - means[idx]) ** 2

    # Calcular desviaciones estándar
    for i in range(num_unique):
        if counts[i] > 0:
            stds[i] = math.sqrt(stds[i] / counts[i])
        else:
            stds[i] = 0.0

    return unique_ids, counts, mins, maxs, means, stds


@numba.njit
def price_zscores(prices: np.ndarray, type_ids: np.ndarray) -> np.ndarray:
    """Calcula el Z-score de cada producto relativo al promedio de su categoría.

    Esta función está acelerada por Numba con JIT. Compara el precio de cada producto
    con la media y desviación estándar de su respectiva categoría de producto. Si
    la desviación estándar de la categoría es 0, el Z-score correspondiente será 0.0.

    Args:
        prices: Arreglo unidimensional de NumPy (float64) con los precios de los productos.
        type_ids: Arreglo unidimensional de NumPy (int64) con los IDs de categoría.

    Returns:
        Arreglo unidimensional de NumPy (float64) conteniendo los Z-scores calculados.
    """
    unique_ids, counts, mins, maxs, means, stds = category_stats(prices, type_ids)
    n = len(prices)
    z_scores = np.zeros(n, dtype=np.float64)

    for i in range(n):
        val = type_ids[i]
        price = prices[i]
        idx = -1
        for j in range(len(unique_ids)):
            if unique_ids[j] == val:
                idx = j
                break
        if idx != -1:
            mean_val = means[idx]
            std_val = stds[idx]
            if std_val > 0.0:
                z_scores[i] = (price - mean_val) / std_val
            else:
                z_scores[i] = 0.0
    return z_scores


def price_zscores_pure(prices: np.ndarray, type_ids: np.ndarray) -> np.ndarray:
    """Calcula el Z-score en Python puro sin decoración JIT ni vectorización.

    Implementa el mismo algoritmo de bucles manuales que la versión acelerada por
    Numba, con propósitos exclusivos de comparación y benchmark en el dashboard.

    Args:
        prices: Arreglo unidimensional de NumPy (float64) con los precios de los productos.
        type_ids: Arreglo unidimensional de NumPy (int64) con los IDs de categoría.

    Returns:
        Arreglo unidimensional de NumPy (float64) conteniendo los Z-scores calculados.
    """
    n = len(prices)
    unique_list = []
    for i in range(n):
        val = type_ids[i]
        found = False
        for item in unique_list:
            if item == val:
                found = True
                break
        if not found:
            unique_list.append(val)

    num_unique = len(unique_list)
    counts = [0] * num_unique
    mins = [float("inf")] * num_unique
    maxs = [float("-inf")] * num_unique
    sums = [0.0] * num_unique

    for i in range(n):
        val = type_ids[i]
        price = prices[i]
        idx = -1
        for j in range(num_unique):
            if unique_list[j] == val:
                idx = j
                break
        if idx != -1:
            counts[idx] += 1
            if price < mins[idx]:
                mins[idx] = price
            if price > maxs[idx]:
                maxs[idx] = price
            sums[idx] += price

    means = [0.0] * num_unique
    for i in range(num_unique):
        if counts[i] > 0:
            means[i] = sums[i] / counts[i]

    sq_diff_sums = [0.0] * num_unique
    for i in range(n):
        val = type_ids[i]
        price = prices[i]
        idx = -1
        for j in range(num_unique):
            if unique_list[j] == val:
                idx = j
                break
        if idx != -1:
            sq_diff_sums[idx] += (price - means[idx]) ** 2

    stds = [0.0] * num_unique
    for i in range(num_unique):
        if counts[i] > 0:
            stds[i] = math.sqrt(sq_diff_sums[i] / counts[i])

    z_scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        val = type_ids[i]
        price = prices[i]
        idx = -1
        for j in range(num_unique):
            if unique_list[j] == val:
                idx = j
                break
        if idx != -1:
            mean_val = means[idx]
            std_val = stds[idx]
            if std_val > 0.0:
                z_scores[i] = (price - mean_val) / std_val
            else:
                z_scores[i] = 0.0

    return z_scores
