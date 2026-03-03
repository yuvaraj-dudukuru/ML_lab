import numpy as np
import pytest
from src.exp_01_stats.core import StatsCalculator

def test_stats_calculator_valid():
    data = [10, 20, 30, 40, 50]
    results = StatsCalculator.calculate(data)
    assert results["Mean"] == 30.0
    assert results["Median"] == 30.0
    assert results["Variance"] == 250.0

def test_stats_calculator_empty():
    with pytest.raises(ValueError, match="Dataset cannot be empty"):
        StatsCalculator.calculate([])

def test_stats_calculator_no_mode():
    data = [1, 2, 3, 4]
    results = StatsCalculator.calculate(data)
    assert results["Mode"] == "No unique mode"
