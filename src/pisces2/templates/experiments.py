"""
Complete experiment configuration templates.

This module defines full experiment configurations by combining model, CV,
training, and processing templates. Each experiment is a dict that can be:
- Used directly in run_config.py
- Exported to JSON or YAML
- Modified for variations

Focus is on recreating existing experiments from example_configs/ directory
for LSTM, LogReg, EasyToClassify, and RandomForest models.
"""

from dataclasses import replace
from . import models, cross_validation, training, processing

def make_experiment(
    model_key: str,
    cv_key: str,
    training_key: str,
    processing_key: str,
    run_extn: str = None,
    **overrides
) -> dict:
    """
    Factory for creating full experiment configs.

    Args:
        model_key: Key in models.MODEL_TEMPLATES
        cv_key: Key in cross_validation.CV_TEMPLATES
        training_key: Key in training.TRAINING_TEMPLATES
        processing_key: Key in processing.PROCESSING_TEMPLATES
        run_extn: Optional run extension for output naming
        **overrides: Additional config overrides

    Returns:
        Complete experiment configuration dict
    """
    model_config = models.MODEL_TEMPLATES[model_key]
    cv_config = cross_validation.CV_TEMPLATES[cv_key]
    training_config = training.TRAINING_TEMPLATES[training_key]
    processing_config = processing.PROCESSING_TEMPLATES[processing_key]

    # Add run_extn to CV config if provided
    if run_extn is not None:
        cv_config = replace(cv_config, run_extn=run_extn)

    experiment = {
        "model_config": model_config,
        "cv_config": cv_config,
        "training_config": training_config,
        "processing_config": processing_config,
        "enable_plotting": overrides.get("enable_plotting", True),
    }

    # Apply any additional overrides
    for key, value in overrides.items():
        if key != "enable_plotting":
            experiment[key] = value

    return experiment

# ============================================================================
# LSTM Experiments
# ============================================================================

EXPERIMENTS = {
    "LSTM_train_healthy_test_hc": make_experiment(
        "lstm_base", "train_healthy_test_hc", "lstm_standard", "spectrogram",
        run_extn="LSTM-tr-healthy"
    ),

    "LSTM_train_clinical_test_hc": make_experiment(
        "lstm_base", "train_clinical_test_all", "lstm_standard", "spectrogram",
        run_extn="LSTM-tr-clinical"
    ),

    "LSTM_train_hc_test_hc": make_experiment(
        "lstm_base", "train_hc_test_hc", "lstm_standard", "spectrogram",
        run_extn="LSTM-tr-hc"
    ),

    "LSTM_train_dreamt_test_all": make_experiment(
        "lstm_base", "train_dreamt_test_all", "lstm_standard", "spectrogram",
        run_extn="LSTM-tr-dreamt"
    ),

    # Mini/quick debug versions
    "LSTM_train_hc_test_hc_mini": make_experiment(
        "lstm_small", "train_hc_test_hc", "quick", "spectrogram",
        run_extn="LSTM-tr-hc-mini"
    ),

    "LSTM_train_clinical_test_hc_mini": make_experiment(
        "lstm_small", "train_clinical_test_all", "quick", "spectrogram",
        run_extn="LSTM-tr-clinical-mini"
    ),

    # ========================================================================
    # LogReg Experiments (Base)
    # ========================================================================

    "LogReg_train_healthy_test_hc": make_experiment(
        "logreg_base", "train_healthy_test_hc", "standard", "frequency_sum",
        run_extn="LogReg-tr-healthy"
    ),

    "LogReg_train_clinical_test_hc": make_experiment(
        "logreg_base", "train_clinical_test_all", "standard", "frequency_sum",
        run_extn="LogReg-tr-clinical"
    ),

    "LogReg_train_hc_test_hc": make_experiment(
        "logreg_base", "train_hc_test_hc", "standard", "frequency_sum",
        run_extn="LogReg-tr-hc"
    ),

    "LogReg_train_dreamt_test_all": make_experiment(
        "logreg_base", "train_dreamt_test_all", "standard", "frequency_sum",
        run_extn="LogReg-tr-dreamt"
    ),

    # ========================================================================
    # LogReg with TV Regularization
    # ========================================================================

    "LogReg_train_healthy_test_hc_TV_reg": make_experiment(
        "logreg_tv_reg", "train_healthy_test_hc", "standard", "frequency_sum",
        run_extn="LogReg-TV-tr-healthy"
    ),

    "LogReg_train_clinical_test_hc_TV_reg": make_experiment(
        "logreg_tv_reg", "train_clinical_test_all", "standard", "frequency_sum",
        run_extn="LogReg-TV-tr-clinical"
    ),

    "TV_LogReg_train_healthy_test_hc": make_experiment(
        "logreg_tv_reg", "train_healthy_test_hc", "standard", "frequency_sum",
        run_extn="TV-LogReg-tr-healthy"
    ),

    # ========================================================================
    # LogReg with FFT Regularization
    # ========================================================================

    "LogReg_train_healthy_test_hc_FFT_reg": make_experiment(
        "logreg_fft_reg", "train_healthy_test_hc", "standard", "frequency_sum",
        run_extn="LogReg-FFT-tr-healthy"
    ),

    # ========================================================================
    # LogReg with L1L2 Regularization
    # ========================================================================

    "LogReg_train_healthy_test_hc_L1L2_reg": make_experiment(
        "logreg_l1l2_reg", "train_healthy_test_hc", "standard", "frequency_sum",
        run_extn="LogReg-L1L2-tr-healthy"
    ),

    # ========================================================================
    # RandomForest Experiments
    # ========================================================================

    "RandomForest_healthy": make_experiment(
        "random_forest", "train_healthy_test_hc", "standard", "spectrogram",
        run_extn="RF-tr-healthy"
    ),

    "RandomForest_clinical": make_experiment(
        "random_forest", "train_clinical_test_all", "standard", "spectrogram",
        run_extn="RF-tr-clinical"
    ),

    "RandomForest_hc": make_experiment(
        "random_forest", "train_hc_test_hc", "standard", "spectrogram",
        run_extn="RF-tr-hc"
    ),

    # RandomForest with frequency_sum preprocessing
    "RandomForest_freq_sum_healthy": make_experiment(
        "random_forest", "train_healthy_test_hc", "standard", "frequency_sum",
        run_extn="RF-freq-tr-healthy"
    ),

    "RandomForest_freq_sum_clinical": make_experiment(
        "random_forest", "train_clinical_test_all", "standard", "frequency_sum",
        run_extn="RF-freq-tr-clinical"
    ),

    # ========================================================================
    # DecisionTree Experiments (Single Tree)
    # ========================================================================

    "DecisionTree_healthy": make_experiment(
        "decision_tree", "train_healthy_test_hc", "standard", "spectrogram",
        run_extn="DT-tr-healthy"
    ),

    "DecisionTree_clinical": make_experiment(
        "decision_tree", "train_clinical_test_all", "standard", "spectrogram",
        run_extn="DT-tr-clinical"
    ),

    "DecisionTree_hc": make_experiment(
        "decision_tree", "train_hc_test_hc", "standard", "spectrogram",
        run_extn="DT-tr-hc"
    ),

    # ========================================================================
    # EasyToClassify Experiments
    # ========================================================================

    "EasyToClassify_healthy": make_experiment(
        "easy_to_classify", "train_healthy_test_hc", "quick", "frequency_sum",
        run_extn="ETC-tr-healthy"
    ),

    "EasyToClassify_clinical": make_experiment(
        "easy_to_classify", "train_clinical_test_all", "quick", "frequency_sum",
        run_extn="ETC-tr-clinical"
    ),

    "EasyToClassify_hc": make_experiment(
        "easy_to_classify", "train_hc_test_hc", "quick", "frequency_sum",
        run_extn="ETC-tr-hc"
    ),

    "EasyToClassify_dreamt": make_experiment(
        "easy_to_classify", "train_dreamt_test_all", "quick", "frequency_sum",
        run_extn="ETC-tr-dreamt"
    ),

    # Variant with stricter threshold
    "EasyToClassify_strict_healthy": make_experiment(
        "easy_to_classify_strict", "train_healthy_test_hc", "quick", "frequency_sum",
        run_extn="ETC-strict-tr-healthy"
    ),
}

# ============================================================================
# Helper Functions
# ============================================================================

def list_experiments() -> list:
    """List all available experiment templates."""
    return sorted(EXPERIMENTS.keys())

def get_experiment(name: str) -> dict:
    """Get experiment config by name."""
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {name}. Available: {list_experiments()}")
    return EXPERIMENTS[name]

def list_experiments_by_model(model_type: str) -> list:
    """List experiments filtered by model type (e.g., 'LSTM', 'LogReg')."""
    return sorted([name for name in EXPERIMENTS.keys() if name.startswith(model_type)])
