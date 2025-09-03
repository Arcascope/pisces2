import numpy as np

def quick_ci95(data: np.ndarray) -> float:
    """Calculate 95% confidence interval for the mean of the data."""
    if len(data) == 0:
        return 0.0
    std_err = np.std(data, ddof=1) / np.sqrt(len(data))
    return 1.96 * std_err