"""
Session 3 - Part 2 - One artificial neuron.

A neuron = weighted sum of inputs + bias, passed through an activation function.
Analogy: deciding whether to go to a party (inputs: friends going, raining, distance).

Run: python 01_single_neuron.py      (no API key needed)
"""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))      # squashes any number into (0, 1)


def neuron(x, w, b):
    z = np.dot(w, x) + b             # STEP 1: weighted sum + bias
    return sigmoid(z)                # STEP 2: activation


# inputs: [friends_going, is_raining, is_far]
weights = np.array([0.8, -0.5, -0.3])   # friends matter most; rain and distance discourage
bias = -0.2                              # slightly prefers staying home

for x in ([1, 0, 0], [1, 1, 1], [0, 1, 1]):
    print(f"inputs {x} -> probability of going = {neuron(np.array(x), weights, bias):.2f}")
