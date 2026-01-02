
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TrainingConfig:

    # Training Parameters
    epochs: int = 50
    batch_size: int = 8
    lr: float = 4.45e-3
    l1reg: float = 3e-6
    weight_decay: float = 3e-3

    # Reproducibility and control
    run_seed: Optional[int] = None
    force_retrain: bool = False

    focal_alpha: Optional[List[float]] = None