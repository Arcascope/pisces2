from typing import List, Optional
from pathlib import Path
import keras
from keras import layers
import numpy as np
import tensorflow as tf
from sklearn.pipeline import Pipeline

import senpy

from pisces2.constants import get_class_names, WAKE_TO_SLEEP_PENALTY
import pisces2.data_sets as pds
import pisces2.utils as utils
import pisces2.constants as constants
from pisces2.model_io import ModelIOBundle
from pisces2.masked_metrics import MaskedMetrics


class CVModel:
    """Protocol for cross-validation compatible models.

    Models implementing this protocol can:
    - Define their own preprocessing from raw data
    - Prepare input/output bundles with caching
    - Train with custom callbacks and metrics
    """

    def prepare_io(
        self,
        data_sets: List[pds.DataSetObject],
        feature_cache_dir: Optional[Path] = None,
    ) -> ModelIOBundle:
        """Extract and preprocess features from raw datasets.

        This method should:
        1. Check feature_cache_dir for cached features
        2. Extract raw features if not cached
        3. Apply model-specific preprocessing
        4. Return ModelIOBundle with X, y, metadata

        Args:
            data_sets: List of DataSetObject instances to process
            feature_cache_dir: Optional directory for caching preprocessed features

        Returns:
            ModelIOBundle containing preprocessed features and labels
        """
        raise NotImplementedError("Models must override this method.")

    def get_preprocessing_pipeline(self) -> Pipeline:
        """Return sklearn Pipeline for this model's preprocessing.

        Returns:
            Pipeline object with model-specific preprocessing steps
        """
        raise NotImplementedError("Models must override this method.")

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
        raise NotImplementedError(
            "Models should define their own training loop that compiles appropriate metrics."
        )


@keras.saving.register_keras_serializable()
class ConvBlock(layers.Layer):
    def __init__(
        self,
        filters: int,
        kernel_size: int,
        dilation_rate: int = 1,
        channels_in: bool = True,
        channels_out: bool = True,
        regularizer: keras.regularizers.Regularizer | None = None,
        use_batchnorm: bool = True,
        activation: str | None = "leaky_relu",
        name: str = None,
    ):
        super(ConvBlock, self).__init__(name=name)
        self.uses_channels_in = channels_in
        self.uses_channels_out = channels_out
        # Conv1D is equivalent to Conv2D with 2nd dimension = 1.
        if not self.uses_channels_in:
            kernel_size = (kernel_size, 1)
            dilation_rate = (dilation_rate, 1)
        # Dilated convolutions are supported in Conv2D, but not Conv1D, in tensorflow lite.
        # Hence we upgraded to Conv2D and reshape the data accordingly.
        self.conv = layers.Conv2D(
            filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding="same",
            activation=None,
            kernel_regularizer=regularizer,
            data_format="channels_last",
            name=f"conv_{name}",
        )
        self.bn = (
            layers.BatchNormalization(name=f"bn_{name}")
            if use_batchnorm
            else layers.Identity()
        )
        self.lky = (
            layers.Activation(activation, name=f"{activation}_{name}")
            if activation is not None
            else layers.Identity()
        )
        self._input_reshaper = (
            layers.Identity() if self.uses_channels_in else self._1d_to_2d_conversion
        )
        self._output_reshaper = (
            layers.Identity() if self.uses_channels_out else self._2d_to_1d_conversion
        )

    def _1d_to_2d_conversion(self, inputs):
        # Reshape for Conv2D compatibility
        return layers.Reshape((-1, 1, inputs.shape[-1]))(inputs)

    def _2d_to_1d_conversion(self, x):
        # Reshape back to original (B, T, F) shape
        return layers.Reshape((-1, self.conv.filters))(x)

    def call(self, inputs, training=False):
        x = self._input_reshaper(inputs)
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = self.lky(x)
        x = self._output_reshaper(x)
        return x

    def get_config(self):
        config = super(ConvBlock, self).get_config()
        config.update(
            {
                "channels_in": self.uses_channels_in,
                "channels_out": self.uses_channels_out,
                "filters": self.conv.filters,
                "kernel_size": self.conv.kernel_size[0],
                "dilation_rate": self.conv.dilation_rate[0],
                "regularizer": keras.utils.serialize_keras_object(
                    self.conv.kernel_regularizer
                ),
            }
        )
        return config


@keras.saving.register_keras_serializable()
class StackedNormedConvBlocks(layers.Layer):
    def __init__(
        self,
        n_layers: int,
        base_filters: int,
        filters_multiplier: int,
        kernel_size: int,
        channels_in: bool = True,
        channels_out: bool = True,
        base_dilation: int = 1,
        dilation_multiplier: int = 1,
        regularizer: keras.regularizers.Regularizer | None = None,
        name: str = None,
    ):
        super(StackedNormedConvBlocks, self).__init__(name=name)
        self.n_layers = n_layers
        self.base_filters = base_filters
        self.filters_multiplier = filters_multiplier
        self.kernel_size = kernel_size
        self.base_dilation = base_dilation
        self.dilation_multiplier = dilation_multiplier
        self.regularizer = regularizer
        self.uses_channels_in = channels_in
        self.uses_channels_out = channels_out

        self.blocks = []
        filters = base_filters
        dilation = base_dilation
        for i in range(n_layers):
            block = ConvBlock(
                filters=int(filters),
                kernel_size=kernel_size,
                dilation_rate=dilation,
                regularizer=regularizer,
                name=f"{name}_block_{i}",
                channels_in=channels_in,
                channels_out=channels_out,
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
        config = super(StackedNormedConvBlocks, self).get_config()
        config.update(
            {
                "n_layers": self.n_layers,
                "base_filters": self.base_filters,
                "filters_multiplier": self.filters_multiplier,
                "kernel_size": self.kernel_size,
                "base_dilation": self.base_dilation,
                "dilation_multiplier": self.dilation_multiplier,
                "regularizer": keras.utils.serialize_keras_object(self.regularizer),
                "channels_in": self.uses_channels_in,
                "channels_out": self.uses_channels_out,
            }
        )
        return config


@keras.saving.register_keras_serializable()
class TwoPathSleepModel(keras.Model, CVModel):
    def __init__(
        self,
        num_classes: int = 2,
        base_filters: int = 4,
        filters_multiplier: int = 3,
        kernel_width: int = 31,
        base_dilation: int = 2,
        dilation_multiplier: int = 3,
        regularization: float = 1e-5,
        regularizer: str | None = "l1",  # "l1" or "l1l2" or None
        softmax_output: bool = False,
        max_pool_size: int = 2,
        channels: int | None = None,
        wide_layers: int = 3,
        narrow_layers: int = 3,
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
        self.main_branch = (
            StackedNormedConvBlocks(
                n_layers=narrow_layers,
                base_filters=self.base_filters,
                filters_multiplier=self.filters_multiplier,
                kernel_size=self.kernel_width,
                regularizer=self._regularizer,
                name="main_branch",
                channels_in=bool(channels),
                channels_out=True,
            )
            if narrow_layers > 0
            else None
        )

        # Wide/dilated branch for long-term temporal context
        self.wide_branch = (
            StackedNormedConvBlocks(
                n_layers=wide_layers,
                base_filters=self.base_filters,
                filters_multiplier=self.filters_multiplier,
                kernel_size=self.kernel_width,
                base_dilation=self.base_dilation,
                dilation_multiplier=self.dilation_multiplier,
                regularizer=self._regularizer,
                name="wide_branch",
                channels_in=bool(channels),
                channels_out=True,
            )
            if wide_layers > 0
            else None
        )

        self.has_branches = (self.main_branch is not None) or (
            self.wide_branch is not None
        )
        self.has_both_branches = (self.main_branch is not None) and (
            self.wide_branch is not None
        )

        self.final_block = ConvBlock(
            filters=self.num_classes,
            kernel_size=5,
            regularizer=self._regularizer,
            name="final_block",
            channels_in=False,
            channels_out=False,
            use_batchnorm=False,
            activation=None,
        )
        self.max_pool = layers.MaxPool1D(pool_size=max_pool_size, strides=max_pool_size, name="final_maxpool")
        self.output_layer = (
            layers.Softmax(name="softmax") if self.softmax_output else layers.Identity()
        )

        if not self.has_branches:
            self.call = self._call_with_final_only
        else:
            if self.has_both_branches:
                self.call = self._call_with_2_branches
            elif self.main_branch is not None:
                self.call = self._call_with_main_only
            else:
                self.call = self._call_with_wide_only

    @property
    def has_wide_branch(self):
        return self.wide_branch is not None

    @property
    def has_main_branch(self):
        return self.main_branch is not None

    def _get_regularizer(self) -> keras.regularizers.Regularizer | None:
        """Return a regularizer for Conv1D layers."""
        return (
            self._l1reg()
            if self.regularizer == "l1"
            else (self._l1l2reg() if self.regularizer == "l1l2" else None)
        )

    def _call_with_2_branches(self, inputs, training=False):
        main_out = self.main_branch(inputs, training=training)
        wide_out = self.wide_branch(inputs, training=training)
        combined = layers.Concatenate()([main_out, wide_out])
        combined = keras.ops.max(combined, axis=-1)
        final_out = self.final_block(combined, training=training)
        final_out = self.max_pool(final_out)
        output = self.output_layer(final_out)
        return output

    def _call_with_main_only(self, inputs, training=False):
        main_out = self.main_branch(inputs, training=training)
        main_out = keras.ops.max(main_out, axis=-1)
        final_out = self.final_block(main_out, training=training)
        final_out = self.max_pool(final_out)
        output = self.output_layer(final_out)
        return output

    def _call_with_wide_only(self, inputs, training=False):
        wide_out = self.wide_branch(inputs, training=training)
        wide_out = keras.ops.max(wide_out, axis=-1)
        final_out = self.final_block(wide_out, training=training)
        final_out = self.max_pool(final_out)
        output = self.output_layer(final_out)
        return output

    def _call_with_final_only(self, inputs, training=False):
        inputs = keras.ops.max(inputs, axis=-1)
        final_out = self.final_block(inputs, training=training)
        final_out = self.max_pool(final_out)
        output = self.output_layer(final_out)
        return output

    def call(self, inputs, training=False):
        raise ValueError("Not initialized?! `.call` is overwritten on init.")

    def _l1reg(self):
        """Return a L1 regularizer for Conv1D layers."""
        return keras.regularizers.L1(self.layer_regularization)

    def _l1l2reg(self):
        """Return a L1L2 regularizer for Conv1D layers."""
        return keras.regularizers.L1L2(l1=self.layer_regularization, l2=1e-4)

    def get_features_cache_name(self, data_set_name: str, subject_id: str | None) -> str:
        base_name = f"{self.__class__.__name__}_{data_set_name}"
        if subject_id is not None:
            base_name += f"_subject_{subject_id}"

        return f"{base_name}_features.npz"

    def get_resampled_cache_name(self, data_set_name: str, subject_id: str) -> str:
        return f"{self.__class__.__name__}_{data_set_name}_subject_{subject_id}_resampled.npz"

    def prepare_io(
        self,
        data_sets: List[pds.DataSetObject],
        feature_cache_dir: Optional[Path] = None,
    ) -> ModelIOBundle:
        """Prepare spectrograms from raw accelerometer data.

        This implementation extracts motion features using spectrograms
        as the input representation for sleep staging.

        Args:
            data_sets: List[DataSetObject] instances to process
            feature_cache_dir: Optional directory for caching preprocessed features

        Returns:
            ModelIOBundle containing spectrogram features and labels
        """
        fs = 32.0  # Target resampling frequency
        window_seconds = 32
        window_step_seconds = 15
        overlap_seconds = window_seconds - window_step_seconds
        window_length = int(fs * window_seconds)
        overlap = int(fs * overlap_seconds)
        use_caching = feature_cache_dir is not None
        if use_caching:
            feature_cache_dir.mkdir(parents=True, exist_ok=True)
        model_ios = []
        for data_set in data_sets:
            for subject_id in data_set.ids:
                single_subject_io_path = (
                    feature_cache_dir
                    / self.get_features_cache_name(data_set.name, subject_id)
                    if use_caching
                    else None
                )
                if (use_caching and single_subject_io_path.exists()):
                    print(
                        f"Loading cached features for {data_set.name} subject {subject_id} from {single_subject_io_path}"
                    )
                    this_io = ModelIOBundle.from_npz(single_subject_io_path)
                    model_ios.append(this_io)
                    continue
                accel_df, psg_df = pds.get_subject_data(data_set, subject_id)
                if accel_df is None or psg_df is None:
                    print(
                        f"Skipping {data_set.name} subject {subject_id} due to missing data."
                    )
                    continue
                # Handle dataset-specific preprocessing
                # TODO: there should be a data set config for this
                if "dreamt" in data_set.name:
                    psg_df = pds.psg_map(
                        psg_df, mapping_dict=pds.PSG_MAPPING_DREAMT
                    )
                if "hf" in data_set.name:
                    psg_df = pds.psg_map(
                        psg_df, mapping_dict=pds.PSG_MAPPING_NO_N4
                    )
                accel_df_aligned, psg_df_aligned = pds.align_trim(accel_df, psg_df)
                psg_df = pds.mask_data(accel_df_aligned, psg_df_aligned)

                accel_np = accel_df_aligned.to_numpy()

                accel_resampled = senpy.resample_accelerometer(
                    timestamps=accel_np[:, 0],
                    x=accel_np[:, 1],
                    y=accel_np[:, 2],
                    z=accel_np[:, 3],
                    target_fs=fs,
                    ts_unit="s",
                )

                jerk_result = senpy.compute_jerk(
                    timestamps=accel_resampled.timestamps_us,
                    x=accel_resampled.x,
                    y=accel_resampled.y,
                    z=accel_resampled.z,
                )

                motion_result = senpy.compute_motion_features(
                    jerk_signal=jerk_result.jerk,
                    fs=fs,
                    window_size=window_length,
                    overlap=overlap,
                )
                # (time, features)
                features = np.stack(
                    [motion_result.frequency_sum,
                     motion_result.heart_rate,
                     motion_result.heart_rate_std,
                     motion_result.breathing_rate,
                     motion_result.breathing_rate_std
                    ], axis=1)
                
                # pad to fixed length
                features = utils.pad_or_truncate(features, target_length=constants.MAX_INPUT_LEN, pad_value=4.0)
                labels = psg_df_aligned[pds.PSG_COL].to_numpy()
                labels = utils.pad_or_truncate(labels, target_length=constants.MAX_INPUT_LEN // 2, pad_value=-2)

                # cache
                this_io = ModelIOBundle(
                    X=features[None, ...],
                    y=labels[None, ...],
                    time=motion_result.spectrogram.times,
                    datasets=np.array([data_set.name]),
                    subject_ids=np.array([subject_id]),
                )
                if use_caching:
                    this_io.save_npz(single_subject_io_path)
                    print(
                        f"Saved cached features for {data_set.name} subject {subject_id} to {single_subject_io_path}"
                    )
                

                model_ios.append(this_io)
        combined_ios = ModelIOBundle.combine(model_ios)
        if feature_cache_dir is not None:
            feature_cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = feature_cache_dir / f"{self.__class__.__name__}_features.npz"
            combined_ios.save_npz(cache_path)

            print(f"Saved cached features to {cache_path}")
        return combined_ios

    def get_preprocessing_pipeline(self) -> Pipeline:
        """Return preprocessing pipeline for this model.

        Returns:
            Pipeline with resampling and spectrogram computation
        """
        from pisces2.processing import Resampling, ComputeSpectrogram

        return Pipeline(
            [
                ("resample", Resampling(target_hz=50.0)),
                (
                    "spectrogram",
                    ComputeSpectrogram(sample_rate_hz=50.0, n_fft=256, hop_length=128),
                ),
            ]
        )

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
        MaskedMetrics.num_classes = self.num_classes

        # compute balanced class weights for focal loss alpha
        class_totals = np.sum(train_y, axis=0)
        total_samples = np.sum(class_totals)
        class_weights = total_samples / (self.num_classes * class_totals)
        MaskedMetrics.focal_alpha = class_weights.tolist()
        MaskedMetrics.focal_alpha[
            0
        ] *= WAKE_TO_SLEEP_PENALTY  # Increase weight for wake class

        # Compile model with masked metrics
        self.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr, weight_decay=weight_decay
            ),
            loss=MaskedMetrics.masked_focal_loss,
            metrics=[
                MaskedMetrics.get_class_accuracy(
                    i, class_name=get_class_names(self.num_classes)[i]
                )
                for i in range(self.num_classes)
            ],
        )

        # Train the model
        history = self.fit(
            train_x,
            train_y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.0,  # Validation handled by CV splits
            verbose=train_verbose,
            callbacks=callbacks,
        )

        return history

    def masked_metrics_compile(self, initial_lr=0.001, weight_decay=1e-5):
        self.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr, weight_decay=weight_decay
            ),
            loss=MaskedMetrics.masked_focal_loss,
            metrics=[
                MaskedMetrics.get_class_accuracy(0, class_name="wake"),
                MaskedMetrics.get_class_accuracy(1, class_name="sleep"),
            ],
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

        history = self.train_with_callbacks(
            train_x=train_x,
            train_y=train_y,
            initial_lr=0.001,
            weight_decay=1e-5,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            train_verbose=verbose,
            fit_seed=fit_seed,
        )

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
        config.update(
            {
                "num_classes": self.num_classes,
                "base_filters": self.base_filters,
                "filters_multiplier": self.filters_multiplier,
                "kernel_width": self.kernel_width,
                "base_dilation": self.base_dilation,
                "dilation_multiplier": self.dilation_multiplier,
                "regularization": self.layer_regularization,
                "regularizer": self.regularizer,
                "softmax_output": self.softmax_output,
            }
        )
        return config


class EasyToClassifyWakeClassifier(keras.Model):
    """For spectrogram inputs.
    Sums along the frequency axis and then applies a Gaussian smoother across `kernel_width` time axis inputs.
    """

    def __init__(
        self,
        kernel_width: int = 5,
        mean_cutoff_scalar=1.0,
        **kwargs,
    ):
        super(EasyToClassifyWakeClassifier, self).__init__(**kwargs)
        self.kernel_width = kernel_width
        self.smoother = self._generate_gaussian_kernel()
        self.mean_cutoff_scalar = mean_cutoff_scalar

    def _generate_gaussian_kernel(self):
        """Compute the gaussian coefficients, then store in Conv1D weights.
        this conv1d is untrainable unless changed.
        """
        # Generate Gaussian kernel
        sigma = self.kernel_width / 6  # Approx 99.7% data within ±3σ
        x = np.linspace(-3 * sigma, 3 * sigma, self.kernel_width)
        gaussian_kernel = np.exp(-0.5 * (x / sigma) ** 2)
        gaussian_kernel /= np.sum(gaussian_kernel)  # Normalize

        # Reshape to fit Conv1D weight shape (kernel_size, input_channels, output_channels)
        gaussian_kernel = gaussian_kernel.reshape((self.kernel_width, 1, 1))

        smoother = layers.Conv1D(
            filters=1,
            kernel_size=self.kernel_width,
            padding="same",
            use_bias=False,
            trainable=False,
            name="gaussian_smoother",
        )
        smoother.build(
            (None, None, 1)
        )  # Input shape: (batch_size, time_steps, channels)
        smoother.set_weights([gaussian_kernel.astype(np.float32)])

        return smoother

    def call(self, inputs, training=False):
        # if inputs has channels dimension, take max along it
        if len(inputs.shape) == 4:
            inputs = keras.ops.max(inputs, axis=-1)  # Shape: (B, T, F)
        # Sum along frequency axis
        freq_sum = keras.ops.sum(inputs, axis=-1, keepdims=True)  # Shape: (B, T, 1)
        # Apply Gaussian smoothing
        freq_sum = self.smoother(freq_sum)
        # Subtract time-averaged signal to center
        time_avg = keras.layers.AveragePooling1D(
            pool_size=self.kernel_width, strides=1, padding="same"
        )(freq_sum)
        freq_sum -= self.mean_cutoff_scalar * time_avg  # Centering
        freq_sum = keras.activations.relu(freq_sum)  # ReLU activation
        return freq_sum

    def make_keras_functional_model(self, input_shape):
        inputs = keras.Input(shape=input_shape)
        outputs = self.call(inputs)
        return keras.Model(inputs=inputs, outputs=outputs)

    def get_config(self):
        config = super(EasyToClassifyWakeClassifier, self).get_config()
        config.update(
            {
                "kernel_width": self.kernel_width,
            }
        )
        return config
