
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TrainingConfig:
    """Training hyperparameters shared across all model types.

    Attributes:
        epochs: Maximum number of training epochs.
        batch_size: Mini-batch size.
        lr: Initial learning rate.
        l1reg: L1 regularisation coefficient.
        weight_decay: L2 weight-decay coefficient.
        run_seed: Random seed for reproducibility (None = non-deterministic).
        force_retrain: If True, retrain even when a checkpoint already exists.
        focal_alpha: Per-class weights for focal loss (None = uniform).
    """

    epochs: int = 50
    batch_size: int = 8
    lr: float = 4.45e-3
    l1reg: float = 3e-6
    weight_decay: float = 3e-3

    # Reproducibility and control
    run_seed: Optional[int] = None
    force_retrain: bool = False

    focal_alpha: Optional[List[float]] = None