"""
Backpropagation (1986) from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - logistic
import numpy as np

def logistic(x):
    """
    Compute the logistic (sigmoid) function elementwise.

    The function maps any real-valued input to the range (0, 1).
    It supports scalars, lists, and NumPy arrays of any shape.

    A numerically stable implementation is used to avoid overflow
    warnings for very large positive or negative inputs.

    Parameters
    ----------
    x : scalar, list, or numpy.ndarray
        The total input to the logistic unit.

    Returns
    -------
    numpy.ndarray
        A float array with the same shape as the input.
        For a scalar input, returns a zero-dimensional array.
    """
    # Convert the input to a floating-point NumPy array.
    x = np.asarray(x, dtype=float)

    # Allocate the output array with the same shape.
    result = np.empty_like(x, dtype=float)

    # Separate non-negative and negative inputs to ensure numerical stability.
    positive = x >= 0

    # For non-negative inputs, use 1 / (1 + exp(-x)).
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))

    # For negative inputs, use the mathematically equivalent stable form:
    # exp(x) / (1 + exp(x)).
    exp_x = np.exp(x[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)

    return result

