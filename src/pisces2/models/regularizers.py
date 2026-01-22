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
        # We replace the cosine similarity with a Heisenberg Uncertainty Principle based loss
        # to enforce a Gaussian-like shape ("eigenfunction family"), while avoiding
        # the trivial 0 solution.

        x_t = self._fft_prep_transpose(x)  # (1, Channels, Filters, Time)

        # --- 1. Avoid Trivial Solution (Mass Penalty) ---
        # Penalize if the total energy is too small.
        # Using a simple barrier: 1 / E
        epsilon = 1e-9
        energy = tf.reduce_sum(tf.square(x_t), axis=-1, keepdims=True)
        mass_penalty = 1.0 / (tf.reduce_mean(energy) + epsilon)

        # --- 2. Gaussian Shape (Heisenberg Uncertainty) ---
        # Minimize var_t * var_f
        # This product is minimized by Gaussian functions.

        # Time Domain Variance
        # Normalize to get a probability distribution
        prob_t = tf.square(x_t) / (energy + epsilon)

        n_time = tf.shape(x_t)[-1]
        dtype = x.dtype
        t_grid = tf.range(n_time, dtype=dtype)  # Shape (T,)

        # Center of mass (Mean Time)
        # t_grid (T,) broadcasts against prob_t (1, C, F, T) -> (1, C, F, T)
        mu_t = tf.reduce_sum(t_grid * prob_t, axis=-1, keepdims=True)

        # Variance in Time: E[(t - mu)^2]
        var_t = tf.reduce_sum(tf.square(t_grid - mu_t) * prob_t, axis=-1, keepdims=True)

        # Frequency Domain Variance
        x_tc = tf.cast(x_t, dtype=tf.complex64)
        x_fft = tf.signal.fft(x_tc)

        power_spec = tf.square(tf.abs(x_fft))
        energy_f = tf.reduce_sum(power_spec, axis=-1, keepdims=True)
        prob_f = power_spec / (energy_f + epsilon)

        # Frequency Grid (distance from DC)
        # FFT indices: 0, 1, ..., N/2, ..., N-1
        # Corresponding freqs (abs): 0, 1, ..., N/2, ..., 1
        indices = tf.range(n_time, dtype=dtype)
        # Distance from 0 (circular)
        f_dist = tf.minimum(indices, tf.cast(n_time, dtype) - indices)

        # Variance in Freq (Second moment around 0/DC)
        var_f = tf.reduce_sum(tf.square(f_dist) * prob_f, axis=-1, keepdims=True)

        # --- Total Loss ---
        # Product of variances (scale invariant)
        uncertainty = var_t * var_f

        # Combined loss
        loss = self.fft * (tf.reduce_mean(uncertainty) + 0.001 * mass_penalty)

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
