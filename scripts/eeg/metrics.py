"""Shared conventions for reviewed EEG power and its reported contrasts."""
import numpy as np

VERSION = "7.0-reviewed-eeg-baseline-crop"
BANDS = {"theta": (4., 7.), "alpha": (8., 13.), "beta": (13., 30.)}


def log_beta_alpha(beta, alpha):
    """Natural log of the ratio of positive linear aggregate powers."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(beta > 0, beta, np.nan)) - np.log(np.where(alpha > 0, alpha, np.nan))


def frontal_log10_power(af7_log10, af8_log10):
    """Average the two linear channel powers before taking log10."""
    scale = np.log(10.)
    with np.errstate(invalid="ignore"):
        return (np.logaddexp(af7_log10 * scale, af8_log10 * scale) - np.log(2.)) / scale


def log_beta_alpha_from_log10(beta_log10, alpha_log10):
    """Use the natural-log convention when only log10 power is available."""
    return (beta_log10 - alpha_log10) * np.log(10.)
