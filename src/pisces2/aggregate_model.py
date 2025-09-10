from typing import Dict
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from keras.models import load_model
from tqdm import tqdm
import pisces2.learning as plearn

CLASS_WEIGHTS = {
    4: [10.0, 0.2, 1.0, 1.0],
    3: [10.0, 0.2, 1.0],
}

class AggregateModelEvaluator:
    """Synthetic module that loads a set of `.keras` models from a cache directory and can apply them to new input data.

    The module supports several inference APIs:
    - `predict_dict`: returns a dictionary of model names (based on cache filename) to predictions.
    - `predict_channels`: returns a tensor of predictions with the separate models organized as channels.
        For example, if there are 20 models, and each has an output of shape (Batch, Time, Classes),
        the output will be of shape (Batch, Time, Classes, 20).
    - `predict_agg`: returns an aggregated prediction using a specified aggregation method (e.g., majority vote or average).
        This filters through `predict_channels` and aggregates the predictions across all models.
    - `evaluate`: evaluates all cached models on the provided data and returns a dictionary of results.
    """

    def __init__(self, model_cache_dir: str, output_dir: str, num_classes: int = 4):
        self.model_cache_dir = Path(model_cache_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self._models_cache = {}
        self.num_classes = num_classes
        self.focal_alpha = CLASS_WEIGHTS.get(num_classes, None)

    def load_cached_models(self) -> Dict[str, tf.keras.Model]:
        """Load all cached models from the specified directory."""
        if not self._models_cache:
            model_files = list(self.model_cache_dir.glob("*.keras"))
            for model_file in model_files:
                print(f"Loading model from {model_file}")
                model_id = model_file.stem
                model = load_model(model_file, compile=False)
                self._models_cache[model_id] = model
        return self._models_cache
    
    def predict(self, X: np.ndarray, verbose: int = 0) -> tf.Tensor:
        """Predict using all cached models and return the predictions as a tensor."""
        return self.predict_agg(X, agg_method="average")

    def predict_dict(self, X: np.ndarray, verbose: int = 0) -> Dict[str, tf.Tensor]:
        """Predict using all cached models."""
        models = self.load_cached_models()
        predictions: Dict[str, tf.Tensor] = {}
        for model_name, model in models.items():
            y_pred = model.predict(X, verbose=verbose)
            predictions[model_name] = y_pred
        return predictions

    def predict_channels(self, X: np.ndarray, channels_axis: int = -1, verbose: int = 0) -> tf.Tensor:
        """Predict using all cached models and return a tensor of predictions with the separate models organized as channels."""
        predictions = self.predict_dict(X, verbose=verbose)
        # Stack predictions along a new axis (channel dimension)
        stacked_predictions = tf.stack(list(predictions.values()), axis=channels_axis)
        return stacked_predictions

    def predict_agg(self, X: np.ndarray, agg_method: str = "majority", verbose: int = 0) -> tf.Tensor:
        # stack in channels-last format
        pc = self.predict_channels(X, channels_axis=-1, verbose=verbose)
        agg_pred = tf.zeros(shape=pc.shape[:-1], dtype=tf.float32)
        if agg_method == "average":
            agg_pred = tf.reduce_mean(pc, axis=-1)
        if agg_method == "majority":
            # Can be thought of adding up one-hot encoded argmax predictions
            # and then taking the argmax of the sum
            one_hot = tf.one_hot(
                # each channel is a model's prediction,
                # so we take the argmax across the class probabilities channel,
                # -> which is the last axis PER channel
                # ---> aka axis -2 in (Batch, Time, Classes, Model Channels) format
                tf.argmax(pc, axis=-2),
                depth=self.num_classes,
                axis=-1,
            )
            agg_pred = tf.reduce_mean(
                one_hot,
                axis=2,
            )
        return agg_pred
    
    def train(self, input_X: np.ndarray, true_y: np.ndarray,
              epochs=10, batch=8, initial_lr=1e-4) -> None:
        """Train all cached models on the provided data."""
        train_dataset = tf.data.Dataset.from_tensor_slices((input_X, true_y))
        train_dataset = train_dataset.shuffle(buffer_size=1024).batch(batch)

        plearn.MaskedMetrics.num_classes = self.num_classes
        plearn.MaskedMetrics.focal_alpha = self.focal_alpha or [10.0] + [1.0] * self.num_classes

        for model_name, model in tqdm(self.load_cached_models().items(), desc="Training models",
                                      total=len(self._models_cache)):
            model.compile(optimizer=keras.optimizers.AdamW(learning_rate=initial_lr),
                          loss=plearn.MaskedMetrics.masked_focal_loss,
                          metrics=[])
            model.fit(train_dataset, epochs=epochs, batch_size=batch, validation_split=0.0,)
            model.save(self.output_dir / f"{model_name}_trained.keras")
