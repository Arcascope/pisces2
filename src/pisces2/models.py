from pathlib import Path
import keras
from keras import layers
import numpy as np
import tensorflow as tf

import pisces2.learning as plearn

@keras.saving.register_keras_serializable()
class Conv2DBlock(layers.Layer):
    def __init__(
        self,
        filters: int,
        kernel_t: int,
        dilation_rate: int = 1,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str = None,
    ):
        super(Conv2DBlock, self).__init__(name=name)
        # Conv1D is equivalent to Conv2D with 2nd dimension = 1.
        # Dilated convolutions are supported in Conv2D, but not Conv1D, in tensorflow lite.
        # Hence we upgraded to Conv2D and reshape the data accordingly.
        self.conv = layers.Conv2D(
            filters,
            kernel_size=(kernel_size, 1),
            dilation_rate=(dilation_rate, 1),
            padding="same",
            activation=None,
            kernel_regularizer=regularizer,
            name=f"conv_{name}",
        )
        self.bn = layers.BatchNormalization(name=f"bn_{name}")
        self.lky = layers.LeakyReLU(name=f"lky_{name}")

    def call(self, inputs, training=False):
        # Reshape for Conv2D compatibility
        x = layers.Reshape((-1, 1, inputs.shape[-1]))(inputs)
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = self.lky(x)
        # Reshape back to original 3D tensor
        x = layers.Reshape((-1, self.conv.filters))(x)
        return x

    def get_config(self):
        config = super(Conv1DBlock, self).get_config()
        config.update({
            "filters": self.conv.filters,
            "kernel_size": self.conv.kernel_size[0],
            "dilation_rate": self.conv.dilation_rate[0],
            "regularizer": keras.utils.serialize_keras_object(self.conv.kernel_regularizer),
        })
        return config

@keras.saving.register_keras_serializable()
class Conv1DBlock(layers.Layer):
    def __init__(
        self,
        filters: int,
        kernel_size: int,
        dilation_rate: int = 1,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str = None,
    ):
        super(Conv1DBlock, self).__init__(name=name)
        # Conv1D is equivalent to Conv2D with 2nd dimension = 1.
        # Dilated convolutions are supported in Conv2D, but not Conv1D, in tensorflow lite.
        # Hence we upgraded to Conv2D and reshape the data accordingly.
        self.conv = layers.Conv2D(
            filters,
            kernel_size=(kernel_size, 1),
            dilation_rate=(dilation_rate, 1),
            padding="same",
            activation=None,
            kernel_regularizer=regularizer,
            name=f"conv_{name}",
        )
        self.bn = layers.BatchNormalization(name=f"bn_{name}")
        self.lky = layers.LeakyReLU(name=f"lky_{name}")

    def call(self, inputs, training=False):
        # Reshape for Conv2D compatibility
        x = layers.Reshape((-1, 1, inputs.shape[-1]))(inputs)
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = self.lky(x)
        # Reshape back to original 3D tensor
        x = layers.Reshape((-1, self.conv.filters))(x)
        return x

    def get_config(self):
        config = super(Conv1DBlock, self).get_config()
        config.update({
            "filters": self.conv.filters,
            "kernel_size": self.conv.kernel_size[0],
            "dilation_rate": self.conv.dilation_rate[0],
            "regularizer": keras.utils.serialize_keras_object(self.conv.kernel_regularizer),
        })
        return config

@keras.saving.register_keras_serializable()
class StackedConv1DBlocks(layers.Layer):
    def __init__(
        self,
        n_layers: int,
        base_filters: int,
        filters_multiplier: int,
        kernel_size: int,
        base_dilation: int = 1,
        dilation_multiplier: int = 1,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str = None,
    ):
        super(StackedConv1DBlocks, self).__init__(name=name)
        self.n_layers = n_layers
        self.base_filters = base_filters
        self.filters_multiplier = filters_multiplier
        self.kernel_size = kernel_size
        self.base_dilation = base_dilation
        self.dilation_multiplier = dilation_multiplier
        self.regularizer = regularizer
        
        self.blocks = []
        filters = base_filters
        dilation = base_dilation
        for i in range(n_layers):
            block = Conv1DBlock(
                filters=int(filters),
                kernel_size=kernel_size,
                dilation_rate=dilation,
                regularizer=regularizer,
                name=f"{name}_block_{i}",
            )
            self.blocks.append(block)
            filters *= filters_multiplier
            dilation *= dilation_multiplier

    def call(self, inputs, training=False):
        x = inputs
        for block in self.blocks:
            x = block(x, training=training)
        return x

    def get_config(self):
        config = super(StackedConv1DBlocks, self).get_config()
        config.update({
            "n_layers": self.n_layers,
            "base_filters": self.base_filters,
            "filters_multiplier": self.filters_multiplier,
            "kernel_size": self.kernel_size,
            "base_dilation": self.base_dilation,
            "dilation_multiplier": self.dilation_multiplier,
            "regularizer": keras.utils.serialize_keras_object(self.regularizer),
        })
        return config

@keras.saving.register_keras_serializable()
class TwoPathSleepModel(keras.Model):
    def __init__(
        self,
        num_classes: int = 2,
        base_filters: int = 4,
        filters_multiplier: int = 3,
        kernel_width: int = 31,
        base_dilation: int = 2,
        dilation_multiplier: int = 3,
        regularization: float = 1e-5,
        regularizer: str | None = "l1", # "l1" or "l1l2" or None
        softmax_output: bool = False,
        channels: int | None = None,
        **kwargs,
    ):
        super(TwoPathSleepModel, self).__init__(**kwargs)
        self.num_classes = num_classes
        self.base_filters = base_filters
        self.filters_multiplier = filters_multiplier
        self.kernel_width = kernel_width
        self.base_dilation = base_dilation
        self.dilation_multiplier = dilation_multiplier
        self.layer_regularization = regularization
        self.regularizer = regularizer
        self.channels = channels

        self.softmax_output = softmax_output

        self._regularizer = self._get_regularizer()

        # Main branch - existing architecture
        self.main_branch = StackedConv1DBlocks(
            n_layers=3,
            base_filters=self.base_filters,
            filters_multiplier=self.filters_multiplier,
            kernel_size=self.kernel_width,
            regularizer=self._regularizer,
            name="main_branch",
        )

        # Wide/dilated branch for long-term temporal context
        self.wide_branch = StackedConv1DBlocks(
            n_layers=3,
            base_filters=self.base_filters,
            filters_multiplier=self.filters_multiplier,
            kernel_size=self.kernel_width,
            base_dilation=self.base_dilation,
            dilation_multiplier=self.dilation_multiplier,
            regularizer=self._regularizer,
            name="wide_branch",
        )

        self.final_block = Conv1DBlock(
            filters=self.num_classes,
            kernel_size=5,
            regularizer=self._regularizer,
            name="final_block",
        )
        self.output_layer = layers.Softmax(name="softmax") \
            if self.softmax_output else layers.Identity()
        

    def _get_regularizer(self) -> keras.regularizers.Regularizer | None:
        """Return a regularizer for Conv1D layers."""
        return self._l1reg() if self.regularizer == "l1" else (
            self._l1l2reg() if self.regularizer == "l1l2" else None
        )

    def call(self, inputs, training=False):
        if self.channels is not None:
            # Max over channels if specified
            # (Batch, Time, Freq, Channels) -> (Batch, Time, Freq, 1)
            inputs_bchw = keras.ops.swapaxes(inputs, 1, 3)  # to (batch, channels, time, freq)
            # collapses the dim
            inputs_b1hw = layers.MaxPooling2D(
                pool_size=(self.channels, 1),
            )(inputs_bchw)
            inputs = keras.ops.swapaxes(inputs_b1hw, 2, 3)  # back to (batch, time, freq)
        main_out = self.main_branch(inputs, training=training)
        wide_out = self.wide_branch(inputs, training=training)
        combined = layers.Concatenate()([main_out, wide_out])
        final_out = self.final_block(combined, training=training)
        output = self.output_layer(final_out)
        return output

    def _l1reg(self):
        """Return a L1 regularizer for Conv1D layers."""
        return keras.regularizers.L1(self.layer_regularization)

    def _l1l2reg(self):
        """Return a L1L2 regularizer for Conv1D layers."""
        return keras.regularizers.L1L2(l1=self.layer_regularization, l2=1e-4)

    def masked_metrics_compile(self, initial_lr=0.001, weight_decay=1e-5):
        self.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr,
                weight_decay=weight_decay),
            loss=plearn.MaskedMetrics.masked_focal_loss,
            metrics=[
                plearn.MaskedMetrics.get_class_accuracy(0, class_name="wake"),
                plearn.MaskedMetrics.get_class_accuracy(1, class_name="sleep"),
            ]
        )
    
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
        if fit_seed is not None:
            print(f"Setting fit seed to {fit_seed} for reproducibility")
            tf.config.experimental.enable_op_determinism()
            keras.utils.set_random_seed(fit_seed)
        self.masked_metrics_compile(
            initial_lr=4.5e-3,
            weight_decay=3e-3
        )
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
        metrics_history = self.fit(
            train_x, train_y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.0,
            verbose=verbose,
            callbacks=callbacks
        )
        # reload best weights
        self.load_weights(checkpoint_path)
        
        # Optionally save to TFLite after training
        if tflite_path is not None:
            self.save_to_tflite(tflite_path)
         
        return metrics_history
    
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
        config = super(TwoPathSleepModel, self).get_config()
        config.update({
            "num_classes": self.num_classes,
            "base_filters": self.base_filters,
            "filters_multiplier": self.filters_multiplier,
            "kernel_width": self.kernel_width,
            "base_dilation": self.base_dilation,
            "dilation_multiplier": self.dilation_multiplier,
            "regularization": self.layer_regularization,
            "regularizer": self.regularizer,
            "softmax_output": self.softmax_output,
        })
        return config
