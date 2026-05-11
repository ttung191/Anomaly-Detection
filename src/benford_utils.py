# Benford's Law utilities
import numpy as np

def benford_distribution():
    """Return Benford's Law distribution for digits 1-9."""
    return np.array([np.log10(1 + 1/d) for d in range(1, 10)])

def benford_deviation(series):
    """
    Calculate deviation of the first-digit distribution of a series from Benford's Law.
    Returns the L2 norm (Euclidean distance) between observed and Benford distribution.
    """
    digits = series.astype(str).str.replace('.', '').str.replace('-', '').str.lstrip('0').str[0]
    digits = digits[digits.isin([str(d) for d in range(1, 10)])]
    observed = digits.value_counts(normalize=True).reindex([str(d) for d in range(1, 10)], fill_value=0).values
    benford = benford_distribution()
    deviation = np.linalg.norm(observed - benford)
    return deviation
