import numpy as np

from src.model import predict
from src.loss import mean_squared_error


def gradient_descent(x, y, weight, bias, learning_rate, epochs):

    history = []
    n = len(x)
    for epoch in range(epochs):

        # 1 generate prediction
        y_pred = predict(x, weight, bias)

        # 2 calculate predict error
        error = y_pred - y

        # 3 calculate gradient
        dw = (2 / n) * np.sum(error * x)
        db = (2 / n) * np.sum(error)

        # 4 update weight and bias
        weight -= learning_rate * dw
        bias -= learning_rate * db

        # 5 calculate loss
        predictions = predict(x, weight, bias)
        loss = mean_squared_error(y, predictions)

        # 6 save history
        history.append(loss)

    return weight, bias, history
