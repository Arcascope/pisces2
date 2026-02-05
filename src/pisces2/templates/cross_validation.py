"""
Cross-validation configuration templates.

This module defines common CV strategies used across pisces2 experiments.
Templates specify training/testing/validation dataset splits and CV parameters.
"""

from pisces2.configuration.cv_configuration import CrossValidationConfig

# ============================================================================
# Training on Healthy, Testing on Heart Conditions
# ============================================================================

CV_TRAIN_HEALTHY_TEST_HC = CrossValidationConfig(
    training_sets=["walch_et_al"],
    testing_sets=["walch_et_al", "hf_cleaned", "dreamt"],
    validation_sets=["hf_healthy"],
    cv_type="LOO",
    mc_iterations=3,
    early_stopping_patience=100,
)

# ============================================================================
# Training on Clinical Population, Testing on All
# ============================================================================

CV_TRAIN_CLINICAL_TEST_ALL = CrossValidationConfig(
    training_sets=["hf_cleaned"],
    testing_sets=["walch_et_al", "hf_cleaned", "dreamt"],
    validation_sets=["hf_healthy"],
    cv_type="LOO",
    mc_iterations=3,
    early_stopping_patience=100,
)

# ============================================================================
# Training on Both HC Datasets, Testing on All
# ============================================================================

CV_TRAIN_HC_TEST_HC = CrossValidationConfig(
    training_sets=["walch_et_al", "hf_cleaned"],
    testing_sets=["walch_et_al", "hf_cleaned", "dreamt"],
    validation_sets=["hf_healthy"],
    cv_type="LOO",
    mc_iterations=1,  # Fewer iterations when using more training data
    early_stopping_patience=100,
)

# ============================================================================
# Training on Dreamt, Testing on All
# ============================================================================

CV_TRAIN_DREAMT_TEST_ALL = CrossValidationConfig(
    training_sets=["dreamt"],
    testing_sets=["walch_et_al", "hf_cleaned", "dreamt"],
    validation_sets=["hf_healthy"],
    cv_type="LOO",
    mc_iterations=3,
    early_stopping_patience=100,
)

# ============================================================================
# Quick Debug CV (fewer MC iterations)
# ============================================================================

CV_QUICK_DEBUG = CrossValidationConfig(
    training_sets=["walch_et_al"],
    testing_sets=["walch_et_al"],
    validation_sets=["hf_healthy"],
    cv_type="LOO",
    mc_iterations=1,  # Fast for debugging
    early_stopping_patience=10,
)

# ============================================================================
# Leave-K-Out Cross-Validation
# ============================================================================

CV_LKO_K5 = CrossValidationConfig(
    training_sets=["walch_et_al"],
    testing_sets=["walch_et_al"],
    validation_sets=["hf_healthy"],
    cv_type="LKO",
    leave_k_out=5,
    mc_iterations=10,
    early_stopping_patience=100,
)

# ============================================================================
# CV Template Registry
# ============================================================================

CV_TEMPLATES = {
    "train_healthy_test_hc": CV_TRAIN_HEALTHY_TEST_HC,
    "train_clinical_test_all": CV_TRAIN_CLINICAL_TEST_ALL,
    "train_hc_test_hc": CV_TRAIN_HC_TEST_HC,
    "train_dreamt_test_all": CV_TRAIN_DREAMT_TEST_ALL,
    "quick_debug": CV_QUICK_DEBUG,
    "lko_k5": CV_LKO_K5,
}
