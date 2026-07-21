"""Tests unitarios para las funciones estadísticas de app/stats.py."""

import numpy as np
from app.stats import category_stats, price_zscores, price_zscores_pure


def test_category_stats_basic() -> None:
    """Valida los cálculos descriptivos básicos por categoría de producto."""
    prices = np.array([10.0, 20.0, 30.0, 100.0, 200.0], dtype=np.float64)
    type_ids = np.array([10, 10, 10, 20, 20], dtype=np.int64)

    unique_ids, counts, mins, maxs, means, stds = category_stats(prices, type_ids)

    assert len(unique_ids) == 2

    # Obtener índices para validar
    idx_10 = int(np.where(unique_ids == 10)[0][0])
    idx_20 = int(np.where(unique_ids == 20)[0][0])

    assert counts[idx_10] == 3
    assert mins[idx_10] == 10.0
    assert maxs[idx_10] == 30.0
    assert means[idx_10] == 20.0
    assert np.isclose(stds[idx_10], np.sqrt(200.0 / 3.0))

    assert counts[idx_20] == 2
    assert mins[idx_20] == 100.0
    assert maxs[idx_20] == 200.0
    assert means[idx_20] == 150.0
    assert np.isclose(stds[idx_20], 50.0)


def test_price_zscores_matches_pure() -> None:
    """Verifica que el cálculo acelerado por Numba e implementado en Python puro coincidan."""
    prices = np.array([15.0, 22.0, 18.0, 50.0, 95.0, 120.0, 30.0], dtype=np.float64)
    type_ids = np.array([1, 1, 1, 2, 2, 2, 1], dtype=np.int64)

    z_numba = price_zscores(prices, type_ids)
    z_pure = price_zscores_pure(prices, type_ids)

    assert np.allclose(z_numba, z_pure)


def test_price_zscores_zero_variance() -> None:
    """Valida que los productos en categorías con desviación estándar cero tengan Z-score de 0."""
    prices = np.array([10.0, 10.0, 50.0], dtype=np.float64)
    type_ids = np.array([1, 1, 2], dtype=np.int64)

    z_numba = price_zscores(prices, type_ids)
    assert np.allclose(z_numba, np.zeros(3, dtype=np.float64))
