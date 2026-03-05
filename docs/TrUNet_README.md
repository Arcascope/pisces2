# Tr-UNet: U-Net Transformer Model

## Overview

The Spectral U-Net Transformer is a hybrid architecture that combines:
- **2D Spectral encoding**: Conv2D over time-frequency spectrogram images
- **Multi-scale temporal U-Net**: Captures patterns from 30s to 4+ minutes
- **Transformer attention**: Flexible attention mechanisms (global, local, or bidirectional causal)
- **Skip connections**: Preserves fine-grained temporal details

## Architecture Details

### Input/Output
- **Input**: Spectrogram `(B, T, F)` where:
  - `B` = batch size
  - `T` = number of 30-second epochs (e.g., 1024)
  - `F` = frequency bins (e.g., 97 for 0-3 Hz)
- **Output**: Per-epoch logits `(B, T, C)` where `C` = number of sleep stage classes

### Components

1. **Spectral Encoder**
   - Conv2D layers treating spectrogram as 2D image (time × frequency)
   - Captures patterns across both time and frequency dimensions
   - Global average pooling over frequency to get temporal features
   - Output: `(B, T, d_model)` feature representation

2. **Temporal U-Net**
   - Multi-scale encoder-decoder architecture
   - Progressive downsampling: 30s → 60s → 2min → 4min
   - Transformer blocks at each scale
   - Skip connections from encoder to decoder

3. **Attention Mechanisms**
   - **Global**: Full attention across all timesteps
   - **Local**: Windowed attention (configurable window size)
   - **Bidirectional Causal**: Forward + backward causal masks (recommended)

## Configuration

### Key Parameters

```json
{
  "d_model": 128,              // Base transformer dimension
  "n_levels": 4,               // Number of U-Net levels (depth)
  "layers_per_level": 2,       // Transformer blocks per level
  "num_heads": 4,              // Attention heads
  "ffn_expansion": 4,          // FFN expansion factor
  "dropout": 0.1,              // Dropout rate
  "bidirectional": true,       // Use bidirectional causal attention
  "local_window": null,        // Local attention window (null = global)
  "regularizer": "l1l2",       // Regularizer for encoder/decoder ("l1", "l1l2", "tv")
  "final_regularizer": "l1l2", // Regularizer for output layer ("l1", "l1l2", "tv")
  "l1reg": 0.0001,            // L1 regularization strength
  "l2reg": 0.0001,            // L2 regularization strength
  "tvreg": 0.0                // Total variation regularization strength
}
```

### Attention Configuration Options

1. **Bidirectional Causal** (Recommended)
   ```json
   "bidirectional": true,
   "local_window": null
   ```
   - Forward and backward causal masks
   - Prevents future/past information leakage respectively
   - Best for sequence-to-sequence prediction

2. **Local Windowed**
   ```json
   "bidirectional": false,
   "local_window": 32
   ```
   - Attends only within ±32 timesteps
   - Efficient for very long sequences
   - Good for local pattern recognition

3. **Global**
   ```json
   "bidirectional": false,
   "local_window": null
   ```
   - Full attention across all timesteps
   - Most computationally expensive
   - Good for shorter sequences

## Regularization Options

The model supports three types of regularization:

1. **L1** (`regularizer: "l1"`)
   - Encourages sparse weights
   - Good for feature selection

2. **L1L2** (`regularizer: "l1l2"`) - Default
   - Combines L1 and L2 penalties
   - Balanced approach

3. **Total Variation** (`regularizer: "tv"`)
   - Penalizes rapid changes in temporal predictions
   - Encourages smooth transitions between sleep stages
   - Particularly useful for sleep staging where abrupt transitions are rare
   - Set `tvreg` parameter to control strength (e.g., 0.01-0.1)

You can set different regularizers for the encoder/decoder (`regularizer`) and output layer (`final_regularizer`).

## Example Configurations

Four example configs are provided in `example_configs/`:

1. **`SpectralUNetTransformer_train_healthy_test_hc.json`**
   - Bidirectional causal attention
   - 4 U-Net levels
   - 4 sleep stage classes

2. **`SpectralUNetTransformer_local_attention.json`**
   - Local windowed attention (window=32)
   - More efficient for long sequences

3. **`SpectralUNetTransformer_global_attention.json`**
   - Global attention
   - 3 U-Net levels (smaller model)

4. **`SpectralUNetTransformer_with_tv_reg.json`**
   - Total variation regularization
   - Encourages smooth temporal predictions

## Usage

### Training

```bash
python -m pisces2.scripts.train_model \
    --config example_configs/SpectralUNetTransformer_train_healthy_test_hc.json
```

### Python API

```python
from pisces2.models.spectral_unet_transformer import (
    SpectralUNetTransformerConfig,
    SpectralUNetTransformerModel
)

# Create config
config = SpectralUNetTransformerConfig(
    num_classes=4,
    d_model=128,
    n_levels=4,
    bidirectional=True,
    dropout=0.1
)

# Instantiate model
model = config.make_model()

# Or directly
model = SpectralUNetTransformerModel(config=config)
```

### Loading from JSON

```python
from pisces2.models.spectral_unet_transformer import SpectralUNetTransformerConfig

config = SpectralUNetTransformerConfig.from_json(
    "example_configs/SpectralUNetTransformer_train_healthy_test_hc.json"
)
model = config.make_model()
```

## Implementation Notes

### Differences from Original PyTorch Version

1. **No Sinusoidal PE**: Uses convolutional positional encoding instead
   - Learned relative position encoding
   - More effective for temporal data
   - Consistent with pisces2 transformer model

2. **Bidirectional Causal Attention**: Added as primary attention mechanism
   - Forward heads: attend to past/current
   - Backward heads: attend to future/current
   - Merged via learned projection

3. **pisces2 Integration**:
   - Follows CVKerasWrapper pattern
   - Uses pisces2 ConvBlock for consistency
   - Compatible with existing training pipeline
   - Serializable with Keras model saving

### Multi-Scale Temporal Hierarchy

The U-Net captures patterns at multiple time scales:
- **Level 0** (30s): Immediate state transitions
- **Level 1** (60s): Short-term sleep architecture
- **Level 2** (2min): Sleep cycle micro-structure
- **Level 3** (4min): Sleep cycle macro-structure

This multi-scale processing is key for capturing both rapid state changes and long-range sleep architecture patterns.

## Model Size

Approximate parameter counts (may vary with configuration):
- **d_model=96, n_levels=3**: ~1.5M parameters
- **d_model=128, n_levels=4**: ~3.5M parameters
- **d_model=256, n_levels=4**: ~12M parameters

Memory usage scales with sequence length and U-Net depth.

## Tips for Best Results

1. **Start with bidirectional causal attention** - generally performs best
2. **Use 4 U-Net levels** for full sleep cycle capture (up to 4-8 minutes)
3. **Reduce to 3 levels** if memory/compute is limited
4. **Local attention** (window=32-64) can speed up training for long sequences
5. **Adjust d_model** based on dataset size (96-128 for smaller, 128-256 for larger)
6. **Dropout 0.1-0.2** helps prevent overfitting

## Citation

Based on the U-Net + Transformer architecture pattern. Adapted for pisces2 sleep staging with:
- Bidirectional causal attention mechanism
- Convolutional positional encoding
- Multi-scale temporal processing

## Files

- **Model**: `src/pisces2/models/spectral_unet_transformer.py`
- **Configs**: `example_configs/SpectralUNetTransformer_*.json`
- **Registration**:
  - `src/pisces2/configuration/__init__.py`
  - `src/pisces2/models/__init__.py`
