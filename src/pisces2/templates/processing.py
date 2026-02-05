"""
Processing configuration templates.

This module defines common preprocessing/feature extraction configurations.
Processing configs are plain dicts (not dataclasses) that specify the
preprocessing type and associated kwargs.
"""

# ============================================================================
# Spectrogram Processing
# ============================================================================

PROCESSING_SPECTROGRAM_DEFAULT = {
    "type": "spectrogram",
    "kwargs": {
        "fmin": 0,
        "fmax": 3.0,
        "time_downsample_rate": 2,
    }
}

PROCESSING_SPECTROGRAM_WIDE = {
    "type": "spectrogram",
    "kwargs": {
        "fmin": 0,
        "fmax": 5.0,  # Wider frequency range
        "time_downsample_rate": 2,
    }
}

PROCESSING_SPECTROGRAM_HIGH_RES = {
    "type": "spectrogram",
    "kwargs": {
        "fmin": 0,
        "fmax": 3.0,
        "time_downsample_rate": 1,  # Higher temporal resolution
    }
}

# ============================================================================
# Frequency Sum Processing
# ============================================================================

PROCESSING_FREQUENCY_SUM = {
    "type": "frequency_sum",
}

# ============================================================================
# Processing Template Registry
# ============================================================================

PROCESSING_TEMPLATES = {
    "spectrogram": PROCESSING_SPECTROGRAM_DEFAULT,
    "spectrogram_default": PROCESSING_SPECTROGRAM_DEFAULT,  # Alias
    "spectrogram_wide": PROCESSING_SPECTROGRAM_WIDE,
    "spectrogram_high_res": PROCESSING_SPECTROGRAM_HIGH_RES,
    "frequency_sum": PROCESSING_FREQUENCY_SUM,
}
