
from typing import List
import keras
import numpy as np
from keras import layers

from pisces2.cv_model import CVModel

class EasyToClassifyWakeClassifier(keras.Model, CVModel):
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
        pass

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