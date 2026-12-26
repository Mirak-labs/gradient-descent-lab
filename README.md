# ROOTS #001 | Gradient Descent Lab

<p align="center">
  <strong>A minimal Machine Learning laboratory built from scratch with Python and NumPy.</strong>
</p>

<p align="center">
  <img src="results/linear_regression.png" width="48%" alt="Linear Regression">
  <img src="results/loss_curve.png" width="48%" alt="Gradient Descent Loss Curve">
</p>

## Overview

This project implements a simple Linear Regression model and its training process using Gradient Descent.

The goal is to understand the mathematical foundations of Machine Learning by implementing the core components manually, rather than relying on high-level ML frameworks.

## Mathematical Foundations

### 1. Linear Model

The model predicts an output using:

$$
\hat{y} = wx + b
$$

Where:
- \(w\): Weight
- \(b\): Bias
- \(x\): Input
- $$\hat{y}$$: Prediction

### 2. Loss Function

The model's performance is measured using Mean Squared Error (MSE):

$$
MSE = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
$$

### 3. Gradient Descent

The parameters are optimized by calculating the partial derivatives:

$$
\frac{\partial MSE}{\partial w}
= \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)x_i
$$

$$
\frac{\partial MSE}{\partial b}
= \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
$$

Then updating the parameters:

$$
w := w-\alpha\frac{\partial MSE}{\partial w}
$$

$$
b := b-\alpha\frac{\partial MSE}{\partial b}
$$

Where $$\alpha$$ is the learning rate.

## Project Structure

```text
gradient-descent-lab/
├── src/
│   ├── model.py
│   ├── loss.py
│   └── optimizer.py
├── experiments/
│   └── linear_regression.py
├── tests/
│   └── test_optimizer.py
├── results/
│   ├── linear_regression.png
│   └── loss_curve.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Results

**Dataset**

```python
x = [1, 2, 3, 4, 5]
y = [2, 4, 6, 8, 10]
```

**Training configuration**

| Parameter | Value |
|---|---:|
| Learning rate | 0.01 |
| Epochs | 1000 |
| Initial weight | 0.0 |
| Initial bias | 0.0 |

**Final results**

| Metric | Value |
|---|---:|
| Learned weight | 1.9952 |
| Learned bias | 0.0174 |
| Initial MSE | 44.000000 |
| Final MSE | 0.000055 |

The model successfully learned an approximation of the relationship:

$$
y = 2x
$$

## Technologies

- Python
- NumPy
- Matplotlib
- Git

## Running the Experiment

Clone the repository:

```bash
git clone https://github.com/Mirak-labs/gradient-descent-lab
cd gradient-descent-lab
```

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install requirements:

```bash
pip install -r requirements.txt
```

Run the experiment from the project root:

```bash
python -m experiments.linear_regression
```

## Learning Objectives

- Understand Linear Regression.
- Implement Mean Squared Error.
- Derive and calculate gradients.
- Understand Batch Gradient Descent.
- Observe model convergence through loss visualization.
- Build a basic ML training pipeline from scratch.

---

<p align="center">
  <strong>ROOTS</strong><br>
  Building from fundamentals.
</p>
