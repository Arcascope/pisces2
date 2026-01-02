
from typing import Dict
import numpy as np
import ydf
from pisces2.models.cv_model import CVModel



class RandomForest(CVModel):
    def __init__(self):
        super().__init__()

        self.forest = ydf.RandomForestLearner(label="psg")
    
    def train_with_callbacks(self, train_x, train_y, val_x, val_y, initial_lr, weight_decay, epochs, batch_size, callbacks, train_verbose = 1, fit_seed = None):
        self.forest.train(
            ds=self.make_input(train_x, train_y),
            valid=self.make_input(val_x, val_y))
    
    def make_input(self, x, y) -> Dict[str, np.ndarray]:
        return {"input": x, "psg": y}