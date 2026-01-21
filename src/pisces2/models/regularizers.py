import keras
import tensorflow as tf


@keras.saving.register_keras_serializable()
class TotalVariationRegularizer(keras.regularizers.Regularizer):
    def __init__(self, l1=0.0, l2=0.0, tv=0.1, fft=0.0):
        self.l1 = l1
        self.l2 = l2
        self.tv = tv
        self.fft = fft

    def __call__(self, x):
        # x shape in your ConvBlock (via Conv2D) is: (Time, 1, Channels, Filters)
        # We want smoothness along the Time dimension (axis 0)

        loss = 0.0

        # Standard L1/L2
        if self.l1 > 0:
            loss += self.l1 * tf.reduce_sum(tf.abs(x))
        if self.l2 > 0:
            loss += self.l2 * tf.reduce_sum(tf.square(x))

        # Total Variation (Smoothness)
        if self.tv > 0:
            # Calculate difference between adjacent time steps
            # diffs = w[t] - w[t-1]
            diffs = x[1:, ...] - x[:-1, ...]
            loss += self.tv * tf.reduce_sum(tf.abs(diffs))

        # FFT-based smoothness penalty on high-frequency components
        if self.fft > 0:
            # loss += self._high_frequency_loss(x)
            loss += self._fft_eigenfunction_loss(x)

        loss -= tf.minimum(x, 0.0)

        return loss

    def _fft_prep_transpose(self, x):
        # x's shape is (Time, 1, Channels, Filters).
        # We want to apply FFT on the Time dimension (axis 0).
        # tf.signal.rfft applies to the last dimension, so we need to transpose.
        x_t = tf.transpose(
            x, perm=[1, 2, 3, 0]
        )  # Now shape is (1, Channels, Filters, Time)

        return x_t

    def _fft_eigenfunction_loss(self, x) -> float:
        x_t = self._fft_prep_transpose(x)
        x_tc = tf.cast(x_t, dtype=tf.complex64)
        full_fft = tf.signal.fft(x_tc)

        loss = self.fft * tf.reduce_mean(tf.abs(x_tc - full_fft))

        return loss

    def _high_frequency_loss(self, x) -> float:
        x_t = self._fft_prep_transpose(x)

        fft_coeffs = tf.signal.rfft(x_t)  # FFT along the last axis (Time)

        # Penalize the sum of magnitudes of high-frequency components (all but DC)
        fft_mags = tf.abs(fft_coeffs)
        high_freq_mags = fft_mags[..., 1:]
        # But use low penalty for high_freq_mags[0], and increasing to hig_freq_mags[-1]
        n_freqs = tf.shape(high_freq_mags)[-1]
        mag_weights = tf.cast(
            tf.linspace(0.0, 1.0, n_freqs),
            dtype=x.dtype,
            # tf.pow(10.0, tf.linspace(0.0, -6.0, n_freqs)), dtype=x.dtype
        )
        high_freq_mags = high_freq_mags * mag_weights
        return self.fft * tf.reduce_sum(high_freq_mags)

    def get_config(self):
        return {"l1": self.l1, "l2": self.l2, "tv": self.tv, "fft": self.fft}
