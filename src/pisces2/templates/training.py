"""
Training configuration templates.

This module defines common training hyperparameter configurations.
Templates specify epochs, batch size, learning rate, weight decay, and seeds.
"""

from pisces2.configuration.training_configuration import TrainingConfig

# ============================================================================
# Standard Training Configurations
# ============================================================================

TRAINING_STANDARD = TrainingConfig(
    run_seed=123,
    epochs=100,
    batch_size=16,
    lr=0.00445,
    weight_decay=0.003,
)

TRAINING_LSTM_STANDARD = TrainingConfig(
    run_seed=123,
    epochs=200,  # LSTMs need more epochs
    batch_size=16,
    lr=0.00445,
    weight_decay=0.003,
)

# ============================================================================
# Quick Debug Training
# ============================================================================

TRAINING_QUICK = TrainingConfig(
    run_seed=123,
    epochs=10,
    batch_size=32,  # Larger batch for faster training
    lr=0.01,
    weight_decay=0.001,
)

TRAINING_VERY_QUICK = TrainingConfig(
    run_seed=123,
    epochs=3,
    batch_size=64,
    lr=0.01,
    weight_decay=0.001,
)

# ============================================================================
# Long Training for Final Models
# ============================================================================

TRAINING_LONG = TrainingConfig(
    run_seed=123,
    epochs=500,
    batch_size=16,
    lr=0.00445,
    weight_decay=0.003,
)

# ============================================================================
# Lower Learning Rate (for fine-tuning)
# ============================================================================

TRAINING_FINE_TUNE = TrainingConfig(
    run_seed=123,
    epochs=100,
    batch_size=16,
    lr=0.001,  # Lower LR for fine-tuning
    weight_decay=0.003,
)

# ============================================================================
# Higher Regularization
# ============================================================================

TRAINING_HIGH_REG = TrainingConfig(
    run_seed=123,
    epochs=100,
    batch_size=16,
    lr=0.00445,
    weight_decay=0.01,  # Higher weight decay
)

# ============================================================================
# Training Template Registry
# ============================================================================

TRAINING_TEMPLATES = {
    "standard": TRAINING_STANDARD,
    "lstm_standard": TRAINING_LSTM_STANDARD,
    "quick": TRAINING_QUICK,
    "very_quick": TRAINING_VERY_QUICK,
    "long": TRAINING_LONG,
    "fine_tune": TRAINING_FINE_TUNE,
    "high_reg": TRAINING_HIGH_REG,
}
