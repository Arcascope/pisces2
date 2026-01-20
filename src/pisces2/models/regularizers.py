import keras
import tensorflow as tf


@keras.saving.register_keras_serializable()
class TotalVariationRegularizer(keras.regularizers.Regularizer):
    def __init__(self, l1=0.0, l2=0.0, tv=0.1):
        self.l1 = l1
        self.l2 = l2
        self.tv = tv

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

        loss -= tf.minimum(x, 0.0)

        return loss

    def get_config(self):
        return {"l1": self.l1, "l2": self.l2, "tv": self.tv}
