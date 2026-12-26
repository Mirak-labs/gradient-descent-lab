import numpy as np


def predict(x, weight, bias):
    """
    Calculate predictions using a linear model.

    Parameters:
        x: Input data
        weight: Model weight
        bias: Model bias

    Returns:
        Predicted values
    """

    return x * weight + bias
