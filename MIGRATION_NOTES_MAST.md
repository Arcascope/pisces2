# MAST Migration to pisces2

## Summary
The MAST (Multi-scale Attention Sleep Transformer) model has been successfully migrated from `autoresearch` to `pisces2`. The optimized hyperparameters from `autoresearch/config/model.json` have been preserved and integrated into the pisces2 configuration system.

## Key Changes

### Files Created
1. **`src/pisces2/models/mast.py`** - Complete MAST implementation
   - All architecture layers with `package="pisces2"` registration
   - `MASTConfig` dataclass extending `ModelConfig`
   - `MASTModel` CVKerasWrapper for training integration

2. **`config/models/mast.json`** - Reference configuration with optimized params
   ```json
   {
     "name": "mast",
     "num_classes": 3,
     "d_model": 64,
     "n_levels": 4,
     "blocks_per_level": 3,
     "use_conv_first": true,
     "conv_kernel": 5,
     "num_heads": 8,
     "ffn_expansion": 4,
     "dropout": 0.2,
     "l1reg": 0.0,
     "l2reg": 0.0001,
     "conv_dilation": 1,
     "use_pos_encoding": false,
     "use_se": false
   }
   ```

3. **`example_configs/MAST_train_healthy_test_healthy.json`** - Example experiment config

### Files Modified
1. **`src/pisces2/configuration/__init__.py`**
   - Added `from pisces2.models.mast import MASTConfig`
   - Added `"mast"` to `get_config_by_name()` routing function

2. **`src/pisces2/models/__init__.py`**
   - Added `from pisces2.models.mast import MASTModel, MASTConfig`
   - Added `"MASTModel": MASTModel` to `MODEL_REGISTRY`
   - Added `isinstance(config, MASTConfig)` branch to `get_model_factory_from_config()`

## Configuration Mapping

### From autoresearch to pisces2

| autoresearch | pisces2 location | Notes |
|---|---|---|
| `config/model.json` fields | `model_config` in JSON | With `"name": "mast"` |
| `focal_alpha: [2.0, 1.0, 3.0]` | `training_config.focal_alpha` | **Important: Not in model_config** |
| `config/training.json` fields | `training_config` in JSON | Same structure |

### Example Full Config
```json
{
  "enable_plotting": true,
  "processing_config": { ... },
  "model_config": {
    "name": "mast",
    "num_classes": 3,
    "d_model": 64,
    ...other fields from config/models/mast.json...
  },
  "cv_config": { ... },
  "training_config": {
    "run_seed": 123,
    "epochs": 100,
    "batch_size": 32,
    "lr": 0.001,
    "weight_decay": 0.00001,
    "focal_alpha": [2.0, 1.0, 3.0]
  }
}
```

## Architecture Differences from autoresearch

### Naming Conflicts Resolved
All conflicts with existing pisces2 layers have been handled with `MAST` prefix:
- `SpectralEncoder` → `MASTSpectralEncoder`
- `TransformerBlock` → `MASTTransformerBlock`
- `ConvBlock1D` → `MASTConvBlock1D`
- `SEBlock` → `MASTSEBlock`
- `SinusoidalPositionalEncoding` → `MASTPositionalEncoding`
- `MultiScaleBlock` → `MASTMultiScaleBlock`
- `Downsample` → `MASTDownsample`
- `Upsample` → `MASTUpsample`
- Inner `MASTModel` layer → `MASTCore` / CVWrapper `MASTModel`

### Layer Registration
All custom layers are registered with Keras:
```python
@keras.saving.register_keras_serializable(package="pisces2")
```

This ensures proper serialization/deserialization when saving `.pisces` model archives.

## Usage

### Quick Start
```bash
# Run MAST experiment with optimized hyperparameters
python run_config.py -j example_configs/MAST_train_healthy_test_healthy.json
```

### Using in Code
```python
from pisces2.models.mast import MASTConfig, MASTModel

# Create config
config = MASTConfig(
    num_classes=3,
    d_model=64,
    n_levels=4,
    blocks_per_level=3,
    # ... other fields ...
)

# Create model
model = MASTModel(config=config)

# Use in cross-validation
model.train_with_callbacks(
    train_x, train_y, val_x, val_y,
    initial_lr=0.001, weight_decay=1e-5,
    epochs=100, batch_size=32, callbacks=[],
)
```

## Verification

All integration tests pass:
- ✓ Import: `from pisces2.models.mast import MASTModel, MASTConfig`
- ✓ Routing: `get_config_by_name("mast")` returns `MASTConfig`
- ✓ Instantiation: Model builds and runs forward pass successfully
- ✓ Config loading: JSON config files parse correctly

## Next Steps

To validate the migration and hyperparameter optimization:
1. Run an experiment: `python run_config.py -j example_configs/MAST_train_healthy_test_healthy.json`
2. Compare performance metrics against autoresearch results
3. Run on clinical datasets (HF, DREAMT) to ensure generalization
4. Generate performance plots via `make_all_plots_v2.sh`

## Notes on focal_alpha

The `focal_alpha` parameter in the optimized config `[2.0, 1.0, 3.0]` is class weights for imbalanced sleep stage distribution:
- Index 0 (Wake): 2.0x weight
- Index 1 (N1/N2): 1.0x weight
- Index 2 (N3/REM): 3.0x weight

This is applied via `training_config.focal_alpha` and passed to `MaskedFocalLoss` at training time. The default behavior (when `focal_alpha` is None) automatically upweights the Wake class by `WAKE_TO_SLEEP_PENALTY` constant.
