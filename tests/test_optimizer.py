import numpy as np

from src.model import predict
from src.loss import mean_squared_error
from src.optimizer import gradient_descent


def test_linear_model():
    x = np.array([1, 2, 3])
    predictions = predict(x, 2, 0)

    expected = np.array([2, 4, 6])

    assert np.allclose(predictions, expected)


def test_mean_squared_error():
    y_true = np.array([2, 4, 6])
    y_pred = np.array([1, 4, 7])

    loss = mean_squared_error(y_true, y_pred)

    assert np.isclose(loss, 2 / 3)


def test_gradient_descent():
    x = np.array([1, 2, 3, 4, 5])
    y = np.array([2, 4, 6, 8, 10])

    initial_weight = 0.0
    initial_bias = 0.0

    initial_loss = mean_squared_error(y, predict(x, initial_weight, initial_bias))

    weight, bias, history = gradient_descent(
        x, y, initial_weight, initial_bias, learning_rate=0.01, epochs=1000
    )

    final_loss = mean_squared_error(y, predict(x, weight, bias))

    assert final_loss < initial_loss
    assert final_loss < 0.001
    assert len(history) == 1000
