import numpy as np


def mean_squared_error(y_true, y_pred):
    """
    Calculate Mean Squared Error.

    Parameters:
        y_true: Actual values
        y_pred: Predicted values

    Returns:
        Mean squared error.

    """
    errors = y_true - y_pred
    squared_errors = errors**2

    mse = np.mean(squared_errors)

    return mse
