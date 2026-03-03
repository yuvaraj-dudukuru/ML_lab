import numpy as np
import pytest
from src.exp_04_linear_regression.core import SimpleLinearRegressionScratch

def test_linear_regression_fit():
    X = np.array([1, 2, 3, 4, 5])
    y = np.array([2, 4, 6, 8, 10])
    model = SimpleLinearRegressionScratch()
    model.fit(X, y)
    assert pytest.approx(model.slope, 0.01) == 2.0
    assert pytest.approx(model.intercept, 0.01) == 0.0

def test_linear_regression_predict():
    X = np.array([1, 2, 3])
    y = np.array([10, 20, 30])
    model = SimpleLinearRegressionScratch()
    model.fit(X, y)
    prediction = model.predict(np.array([4]))
    assert pytest.approx(prediction[0], 0.01) == 40.0
