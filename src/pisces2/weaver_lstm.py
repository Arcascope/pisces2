from pathlib import Path
from typing import List
import numpy as np
import keras
from keras import layers
import tensorflow as tf

from pisces2.masked_metrics import MaskedMetrics


@keras.saving.register_keras_serializable()
class LocalGlobalLSTM(keras.Model):
    def __init__(
        self,
        num_classes=2,
        feature_channels=3,
        local_hidden_dim=128,
        global_hidden_dim=256,
        dropout=0.1,
    ):
        super(LocalGlobalLSTM, self).__init__()

        # Store initialization parameters for serialization
        self.feature_channels = feature_channels or 1
        self.local_hidden_dim = local_hidden_dim
        self.global_hidden_dim = global_hidden_dim
        self.dropout_rate = dropout
        self.num_classes = num_classes

        # Local LSTM - bidirectional
        self.local_lstm = layers.Bidirectional(
            layers.LSTM(local_hidden_dim, return_sequences=True)
        )

        # Local FC layers
        self.local_dense1 = layers.Dense(local_hidden_dim, activation="relu")
        self.local_dropout = layers.Dropout(dropout)
        self.local_dense2 = layers.Dense(local_hidden_dim)

        # Global LSTM - bidirectional
        self.global_lstm = layers.Bidirectional(
            layers.LSTM(global_hidden_dim, return_sequences=True)
        )

        # Final classification layer
        self.fc = layers.Dense(num_classes)
        self.softmax = layers.Softmax(axis=-1)

    def call(self, x, lengths=None, training=None):
        batch_size = keras.ops.shape(x)[0]
        time_steps = keras.ops.shape(x)[1]
        feature_dim = keras.ops.shape(x)[2]

        # Reshape: (batch, time_steps, channels, features) -> (batch*time_steps, channels, features)
        x_reshaped = keras.ops.reshape(
            x, (batch_size * time_steps, feature_dim, self.feature_channels)
        )

        # Local LSTM
        local_lstm_out = self.local_lstm(x_reshaped)

        # Flatten and apply FC layers
        # local_lstm_out = keras.ops.reshape(local_lstm_out, (batch_size * time_steps, -1))
        local_lstm_out = self.local_dense1(local_lstm_out)
        local_lstm_out = self.local_dropout(local_lstm_out, training=training)
        local_lstm_out = self.local_dense2(local_lstm_out)

        # Reshape to (batch, time_steps, local_hidden_dim)
        local_lstm_out = keras.ops.reshape(
            local_lstm_out,
            (batch_size, time_steps, feature_dim * self.local_hidden_dim),
        )

        # Create mask from lengths if provided
        mask = None
        if lengths is not None:
            mask = keras.ops.arange(time_steps)[None, :] < lengths[:, None]

        # Global LSTM with masking
        global_lstm_out = self.global_lstm(local_lstm_out, mask=mask)

        # Final classification
        output = self.fc(global_lstm_out)

        # Match input to output ratio
        output = keras.layers.MaxPool1D(pool_size=2, strides=2)(output)

        return output
    
    def masked_metrics_compile(self, initial_lr=0.001, weight_decay=0.0):
        MaskedMetrics.num_classes = self.num_classes
        MaskedMetrics.focal_alpha = [0.5] + [0.5 / (self.num_classes - 1)] * (self.num_classes - 1)
        self.compile(
            optimizer=keras.optimizers.Adam(learning_rate=initial_lr, weight_decay=weight_decay),
            loss=MaskedMetrics.masked_focal_loss,
            metrics=[
                *[MaskedMetrics.get_class_accuracy(i, class_name=name) for i, name in enumerate(self._get_sleep_class_names())],
            ]
        )
    
    def _get_sleep_class_names(self):
        if self.num_classes == 2:
            return ["wake", "sleep"]
        elif self.num_classes == 3:
            return ["wake", "nrem", "rem"]
        elif self.num_classes == 4:
            return ["wake", "nrem1", "nrem2", "rem"]
        else:
            raise ValueError(f"Unsupported number of classes: {self.num_classes}")

    def train_with_early_stopping(
        self,
        train_x,
        train_y,
        checkpoint_path: str | Path,
        verbose: int = 1,
        epochs: int = 150,
        batch_size: int = 32,
        stopping_patience: int = 30,
        lr_reduce_patience: int = 15,
        fit_seed: int | None = None,
        tflite_path: str | Path | None = None,
    ):
        monitor_metric = "loss"
        metric_mode = "min"
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                patience=stopping_patience,
                restore_best_weights=True,
                verbose=0,
                mode=metric_mode,
            ),
            keras.callbacks.ModelCheckpoint(
                checkpoint_path,
                monitor=monitor_metric,
                save_best_only=True,
                verbose=0,
                mode=metric_mode,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                factor=0.8,
                patience=lr_reduce_patience,
                min_lr=1e-6,
                verbose=0,
                mode=metric_mode,
            ),
        ] 

        if fit_seed is not None:
            print(f"Setting fit seed to {fit_seed} for reproducibility")
            tf.config.experimental.enable_op_determinism()
            keras.utils.set_random_seed(fit_seed)
        self.masked_metrics_compile(
            initial_lr=4.5e-3,
            weight_decay=3e-3
        )
        metrics_history = self.fit(
            train_x, train_y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.0,
            verbose=verbose,
            callbacks=callbacks
        )
        
        # Optionally save to TFLite after training
        if tflite_path is not None:
            self.save_to_tflite(tflite_path)
            
        return metrics_history
    def train_with_callbacks(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        initial_lr: float,
        weight_decay: float,
        epochs: int,
        batch_size: int,
        callbacks: List[keras.callbacks.Callback],
        train_verbose: int = 1,
        fit_seed: int | None = None,
    ):
        """Train model with custom callbacks and metrics.

        Args:
            train_x: Training input data
            train_y: Training labels
            initial_lr: Initial learning rate
            weight_decay: Weight decay for AdamW
            epochs: Number of training epochs
            batch_size: Batch size
            callbacks: List of Keras callbacks
            train_verbose: Verbosity level for training

        Returns:
            Training history from model.fit()
        """
        if fit_seed is not None:
            print(f"Setting fit seed to {fit_seed} for reproducibility")
            tf.config.experimental.enable_op_determinism()
            keras.utils.set_random_seed(fit_seed)
        self.masked_metrics_compile(
            initial_lr=initial_lr,
            weight_decay=weight_decay
        )
        history = self.fit(
            train_x, train_y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.0,
            verbose=train_verbose,
            callbacks=callbacks
        )

        return history

    def save_to_tflite(self, tflite_path: str | Path) -> None:
        """Convert and save the model to TFLite format."""
        import tensorflow as tf
        converter = tf.lite.TFLiteConverter.from_keras_model(self)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float32]
        tflite_model = converter.convert()
        
        tflite_path = Path(tflite_path)
        with open(tflite_path, "wb") as f:
            f.write(tflite_model)
        print(f"Converted model to TFLite and saved to {tflite_path}")

    def get_config(self):
        config = super(LocalGlobalLSTM, self).get_config()
        config.update({
            "local_hidden_dim": self.local_hidden_dim,
            "global_hidden_dim": self.global_hidden_dim,
            "dropout": self.dropout_rate,
            "n_class": self.num_classes,
        })
        return config