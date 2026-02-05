"""
Model configuration templates.

This module defines pre-configured model templates for common architectures.
Focus is on LSTM, LogReg, EasyToClassify, and RandomForest models as requested.

Each template is a Config dataclass instance that can be:
- Used directly in code
- Modified via dataclass.replace()
- Exported to JSON/YAML
- Registered in MODEL_TEMPLATES dict for lookup
"""

from pisces2.models import (
    LocalGlobalLSTMConfig,
    TwoPathModelConfig,
    RandomForestConfig,
    EasyToClassifyWakeConfig,
    TimePCAClassifierConfig,
)
import pisces2.constants as constants

# ============================================================================
# LSTM Templates
# ============================================================================

LSTM_BASE = LocalGlobalLSTMConfig(
    num_classes=2,
    feature_channels=1,
    local_hidden_dim=48,
    global_hidden_dim=96,
    x_length=1024,
    y_length=1024,
    dropout=0.0,
)

LSTM_LARGE = LocalGlobalLSTMConfig(
    num_classes=2,
    feature_channels=1,
    local_hidden_dim=96,
    global_hidden_dim=192,
    x_length=1024,
    y_length=1024,
    dropout=0.2,
)

LSTM_SMALL = LocalGlobalLSTMConfig(
    num_classes=2,
    feature_channels=1,
    local_hidden_dim=24,
    global_hidden_dim=48,
    x_length=1024,
    y_length=1024,
    dropout=0.0,
)

# ============================================================================
# Logistic Regression Templates (TwoPath with 0 layers)
# ============================================================================

LOGREG_BASE = TwoPathModelConfig(
    num_classes=2,
    base_dilation=2,
    base_filters=4,
    dilation_multiplier=3,
    filters_multiplier=3,
    kernel_width=101,
    n_main_layers=0,  # 0 layers = logistic regression
    n_dilated_layers=0,
    l1reg=3.0e-05,
    x_length=1024,
    y_length=1024,
)

LOGREG_TV_REG = TwoPathModelConfig(
    num_classes=2,
    base_dilation=2,
    base_filters=4,
    dilation_multiplier=3,
    filters_multiplier=3,
    kernel_width=101,
    n_main_layers=0,
    n_dilated_layers=0,
    l1reg=1.0e-3,
    tvreg=1.0e-5,  # Total variation regularization
    final_regularizer="tv",
    fftreg=0.0,
    x_length=1024,
    y_length=1024,
)

LOGREG_FFT_REG = TwoPathModelConfig(
    num_classes=2,
    base_dilation=2,
    base_filters=4,
    dilation_multiplier=3,
    filters_multiplier=3,
    kernel_width=101,
    n_main_layers=0,
    n_dilated_layers=0,
    l1reg=1.0e-3,
    tvreg=0.0,
    final_regularizer="fft",
    fftreg=1.0e-5,  # FFT regularization
    x_length=1024,
    y_length=1024,
)

LOGREG_L1L2_REG = TwoPathModelConfig(
    num_classes=2,
    base_dilation=2,
    base_filters=4,
    dilation_multiplier=3,
    filters_multiplier=3,
    kernel_width=101,
    n_main_layers=0,
    n_dilated_layers=0,
    l1reg=1.0e-3,
    l2reg=1.0e-3,
    final_regularizer="l1l2",
    x_length=1024,
    y_length=1024,
)

# ============================================================================
# RandomForest Templates
# ============================================================================

RANDOM_FOREST_BASE = RandomForestConfig(
    num_classes=2,
    num_trees=300,
    x_length=1024,
    y_length=1024,
    window=19,  # Odd number for symmetric sliding window
    # YDF hyperparameters (using defaults, can be tuned with HPO)
    max_depth=None,  # Unlimited depth
    min_examples=5,
    bootstrap_size_ratio=1.0,
    num_candidate_attributes_ratio=1.0,
    growing_strategy="LOCAL",
    split_axis="AXIS_ALIGNED",
)

RANDOM_FOREST_LARGE = RandomForestConfig(
    num_classes=2,
    num_trees=500,
    x_length=1024,
    y_length=1024,
    window=19,
    # YDF hyperparameters
    max_depth=None,
    min_examples=5,
    bootstrap_size_ratio=1.0,
    num_candidate_attributes_ratio=1.0,
    growing_strategy="LOCAL",
    split_axis="AXIS_ALIGNED",
)

RANDOM_FOREST_SMALL = RandomForestConfig(
    num_classes=2,
    num_trees=100,
    x_length=1024,
    y_length=1024,
    window=19,
    # YDF hyperparameters
    max_depth=None,
    min_examples=5,
    bootstrap_size_ratio=1.0,
    num_candidate_attributes_ratio=1.0,
    growing_strategy="LOCAL",
    split_axis="AXIS_ALIGNED",
)

DECISION_TREE = RandomForestConfig(
    num_classes=2,
    num_trees=1,  # Single tree = CART decision tree
    x_length=1024,
    y_length=1024,
    window=19,
    # YDF hyperparameters (CART doesn't use subsample/num_candidate_attributes_ratio)
    max_depth=None,
    min_examples=5,
    bootstrap_size_ratio=1.0,
    num_candidate_attributes_ratio=1.0,
    growing_strategy="LOCAL",
    split_axis="AXIS_ALIGNED",
)

# ============================================================================
# EasyToClassify Templates
# ============================================================================

EASY_TO_CLASSIFY_BASE = EasyToClassifyWakeConfig(
    num_classes=2,
    kernel_width=90,  # Smoothing kernel width in time steps
    mean_cutoff_scalar=1.0,  # Threshold multiplier
    trainable=False,  # Heuristic model, not trainable
    x_length=1024,
    y_length=1024,
)

EASY_TO_CLASSIFY_STRICT = EasyToClassifyWakeConfig(
    num_classes=2,
    kernel_width=90,
    mean_cutoff_scalar=1.5,  # Higher threshold = more conservative wake detection
    trainable=False,
    x_length=1024,
    y_length=1024,
)

EASY_TO_CLASSIFY_SENSITIVE = EasyToClassifyWakeConfig(
    num_classes=2,
    kernel_width=90,
    mean_cutoff_scalar=0.5,  # Lower threshold = more sensitive wake detection
    trainable=False,
    x_length=1024,
    y_length=1024,
)

# ============================================================================
# TimePCA Templates (included for completeness)
# ============================================================================

TIME_PCA_BASE = TimePCAClassifierConfig(
    num_classes=2,
    num_modes=10,  # Number of PCA components
    smoothing=0.1,
    x_length=1024,
    y_length=1024,
)

# ============================================================================
# Model Template Registry
# ============================================================================

MODEL_TEMPLATES = {
    # LSTM variants
    "lstm_base": LSTM_BASE,
    "lstm_large": LSTM_LARGE,
    "lstm_small": LSTM_SMALL,
    # Logistic regression variants
    "logreg_base": LOGREG_BASE,
    "logreg_tv_reg": LOGREG_TV_REG,
    "logreg_fft_reg": LOGREG_FFT_REG,
    "logreg_l1l2_reg": LOGREG_L1L2_REG,
    # Random forest variants
    "random_forest": RANDOM_FOREST_BASE,
    "random_forest_base": RANDOM_FOREST_BASE,  # Alias
    "random_forest_large": RANDOM_FOREST_LARGE,
    "random_forest_small": RANDOM_FOREST_SMALL,
    "decision_tree": DECISION_TREE,
    # EasyToClassify variants
    "easy_to_classify": EASY_TO_CLASSIFY_BASE,
    "easy_to_classify_base": EASY_TO_CLASSIFY_BASE,  # Alias
    "easy_to_classify_strict": EASY_TO_CLASSIFY_STRICT,
    "easy_to_classify_sensitive": EASY_TO_CLASSIFY_SENSITIVE,
    # TimePCA
    "time_pca": TIME_PCA_BASE,
}
