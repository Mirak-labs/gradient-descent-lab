import numpy as np

from src.model import predict
from src.loss import mean_squared_error
from src.optimizer import gradient_descent

# dataset
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 6, 8, 10])

# initial model parameter
weight = 0.0
bias = 0.0

# training configuration
learning_rate = 0.01
epochs = 1000

# initial loss
initial_loss = mean_squared_error(y, predict(x, weight, bias))

# train the model

weight, bias, history = gradient_descent(x, y, weight, bias, learning_rate, epochs)

# final prediction
predictions = predict(x, weight, bias)

# evaluete the model
final_loss = mean_squared_error(y, predictions)

# display the result

print("TRAINING RESULTS")
print("---------------------")
print(f"learned weight: {weight:.4f}")
print(f"learned bias: {bias:.4f}")
print(f"Predictions: {predictions}")
print(f"Final MSE: {final_loss:.6f}")
print(f"Initial MSE: {initial_loss:.6f}")

import matplotlib.pyplot as plt

# DARK THEME
plt.style.use("dark_background")

plt.rcParams.update(
    {
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#0d1117",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "text.color": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#30363d",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "font.family": "DejaVu Sans",
    }
)

# plot 1

plt.figure(figsize=(8, 5))

plt.scatter(x, y, label="Actual data", color="#00d4ff", s=70, zorder=3)

plt.plot(x, predictions, label="Predictions", color="#ffb000", linewidth=2.5)

plt.xlabel("X")
plt.ylabel("Y")
plt.title("ROOTS | Linear Regression")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig(
    "results/linear_regression.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=plt.gcf().get_facecolor(),
)
plt.show()

# plot 2

plt.figure(figsize=(8, 5))

plt.plot(history, color="#00d4ff", linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.title("ROOTS | Gradient Descent - Loss Curve")

plt.grid()
plt.tight_layout()
plt.savefig(
    "results/loss_curve.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=plt.gcf().get_facecolor(),
)
plt.show()
