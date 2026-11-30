"""
Session 2 - Part 4 - The same model with scikit-learn.
Libraries hide the training loop - knowing what's inside helps you debug real models.

Run: python 04_sklearn_comparison.py
"""
import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(42)
size = rng.uniform(5, 30, 100)
price = 3 * size + 50 + rng.normal(0, 8, 100)

model = LinearRegression().fit(size.reshape(-1, 1), price)   # sklearn wants a 2-D input
print(f"sklearn learned: price = {model.coef_[0]:.2f} * size + {model.intercept_:.2f}")
print("Prediction for 2000 sq ft (size=20):", round(model.predict([[20]])[0], 1), "thousand $")
