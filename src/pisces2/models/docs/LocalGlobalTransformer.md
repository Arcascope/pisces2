# LocalGlobalTransformer Architecture

`transformer_model.py`

## Overview

The `TransformerModel` is a direct translation of the [`LocalGlobalLSTM`](../weaver_lstm.py) into transformer language. Both follow the same core idea: **process local patterns first, then reason about long-range dependencies**.

## Two-Stage Local-then-Global Processing

In the LSTM version (`weaver_lstm.py`):

1. A **bidirectional LSTM** + dense layers capture local temporal patterns
2. A second **bidirectional LSTM** sees the full sequence for global context

The transformer translates this directly:

1. **Local transformer blocks** use windowed attention (`LocalMultiHeadAttention`) -- each position only attends within `window_size` timesteps on each side. This is computationally cheaper and forces the network to learn short-range features (e.g. waveform shape within a single sleep epoch).
2. **Global transformer blocks** use standard full attention -- every position can attend to every other position. This captures long-range dependencies (e.g. how sleep stages transition across the night).

```
Input (time_steps, features)
  |
  v
Dense projection --> hidden_dim          # map raw features into attention space
  |
  v
Sinusoidal positional encoding           # inject position information
  |
  v
Local transformer blocks (x N)           # windowed attention for short-range patterns
  |
  v
Global transformer blocks (x M)          # full attention for long-range dependencies
  |
  v
LayerNorm
  |
  v
Dense classifier --> num_classes         # per-timestep class logits
  |
  v
MaxPool1D (optional)                     # downsample to match label resolution
```

## Role of the Dense Layers

The Dense layers serve specific structural roles:

- **Input projection** (`Dense -> hidden_dim`): The raw input features have a different dimensionality than `hidden_dim`. This linear projection maps them into the space where attention operates -- standard transformer practice.
- **FFN inside each TransformerBlock** (`Dense -> GELU -> Dense`): The feed-forward network within each block is standard transformer design from "Attention Is All You Need." Attention mixes information *across positions*; the FFN transforms information *within each position*. They serve complementary roles.
- **Output classifier** (`Dense -> num_classes`): A simple linear head that projects from `hidden_dim` to per-timestep class logits.

## Pre-Norm Architecture

The block structure is:

```
x -> LayerNorm -> Attention -> Dropout -> Add(residual)
  -> LayerNorm -> FFN       -> Dropout -> Add(residual)
```

This is the **pre-norm** variant, which trains more stably than the original post-norm transformer. This matters here because the model is relatively small and the sequences are long.

## Time Downsampling

The input sequence (`x_length`) can be longer than the desired output (`y_length`) -- e.g. raw sensor data at higher temporal resolution than sleep stage labels. `MaxPool1D` collapses adjacent timesteps into one, matching the label resolution. This approach is shared with the LSTM architecture.

## Local Attention Mechanism

`LocalMultiHeadAttention` constructs a boolean mask where position `i` can only attend to positions within `[i - window_size, i + window_size]`. This is passed to Keras's `MultiHeadAttention` as an `attention_mask`. The window size is a hyperparameter (`local_window` in config).

## Configuration

See `TransformerModelConfig` for all hyperparameters. Key defaults:

| Parameter | Default | Description |
|---|---|---|
| `hidden_dim` | 64 | Transformer hidden state dimension |
| `num_heads` | 4 | Attention heads (hidden_dim must be divisible) |
| `num_local_layers` | 1 | Local attention transformer blocks |
| `num_global_layers` | 1 | Global attention transformer blocks |
| `local_window` | 32 | Timesteps on each side for local attention |
| `ffn_expansion` | 4 | FFN intermediate size = hidden_dim * this |
| `dropout` | 0.1 | Dropout rate |
