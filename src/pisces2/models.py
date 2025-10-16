import keras
from keras import layers
import numpy as np
import tensorflow as tf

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
        self.conv = layers.Conv1D(
            filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding="same",
            activation=None,
            kernel_regularizer=regularizer,
            name=f"conv_{name}",
        )
        self.bn = layers.BatchNormalization(name=f"bn_{name}")
        self.lky = layers.LeakyReLU(name=f"lky_{name}")

    def call(self, inputs, training=False):
        x = self.conv(inputs)
        x = self.bn(x, training=training)
        x = self.lky(x)
        return x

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

class TwoPathSleepModel(keras.Model):
    def __init__(
        self,
        num_classes: int = 2,
        base_filters: int = 4,
        filters_multiplier: int = 2,
        kernel_width: int = 5,
        base_dilation: int = 2,
        dilation_multiplier: int = 2,
        regularization: float = 1e-5,
        regularizer: str | None = "l1", # "l1" or "l1l2" or None
        softmax_output: bool = False,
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
            padding="same",
            activation=None,
            kernel_regularizer=self._regularizer,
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
        main_out = self.main_branch(inputs, training=training)
        wide_out = self.wide_branch(inputs, training=training)
        combined = layers.Concatenate()([main_out, wide_out])
        final_out = self.final_block(combined, training=training)
        output = self.output_layer(final_out)
        return output

    def _l1reg(self):
        """Return a L1 regularizer for Conv1D layers."""
        return keras.regularizers.L1(self.config.l1reg)

    def _l1l2reg(self):
        """Return a L1L2 regularizer for Conv1D layers."""
        return keras.regularizers.L1L2(l1=self.config.l1reg, l2=1e-4)
