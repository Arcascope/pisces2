# Adding a New Model

## TL;DR

If you already have a `ModelConfig` dataclass and a `CVModel` subclass:

1. **Register the config** in `src/pisces2/configuration/__init__.py`:
   - Add an import for your config class
   - Add an `if` branch in `get_config_by_name()` mapping a string key to your config class

2. **Use it in JSON** with that key as the `"name"` field:
   ```json
   {
     "model_config": {
       "name": "my_model",
       "num_classes": 2,
       ...
     }
   }
   ```

That's it. The rest of the system (cross-validation, saving/loading, HPO) picks up
the model automatically through the config's `make_model()` method.

---

## Full Guide: Writing a New Model from Scratch

### 1. Understand the class hierarchy

```
ModelConfig          (dataclass — hyperparameters + make_model())
    │
    ▼
CVModel              (abstract — defines the training/save/load contract)
    │
    ▼
CVKerasWrapper       (concrete base for Keras models — handles weight I/O)
    │
    ▼
YourModel            (your architecture)
```

- **`ModelConfig`** (`configuration/model_configuration.py`) is a `@dataclass` with three required fields: `num_classes`, `x_length`, `y_length`. Your config subclass adds whatever hyperparameters your architecture needs.
- **`CVModel`** (`models/cv_model.py`) is the abstract base. It defines the contract the cross-validation orchestrator relies on.
- **`CVKerasWrapper`** (`models/cv_keras_wrapper.py`) implements weight save/load for Keras models. If your model uses Keras, subclass this instead of `CVModel` directly.

### 2. Create the config dataclass

Create a new file in `src/pisces2/models/`, e.g. `my_model.py`. Define a config
dataclass that inherits from `ModelConfig`:

```python
from dataclasses import asdict, dataclass
from pisces2.configuration.model_configuration import ModelConfig
from pisces2 import constants

@dataclass
class MyModelConfig(ModelConfig):
    # Required (inherited): num_classes, x_length, y_length
    hidden_dim: int = 64
    dropout: float = 0.1
    l1reg: float = 1e-3
    x_length: int = constants.MAX_INPUT_LEN
    y_length: int = constants.MAX_INPUT_LEN // 2
    returns_logits: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def make_model(self):
        return MyModel(config=self)
```

Key points:
- `make_model()` must return an instance of your model class. This is how the orchestrator creates model instances.
- `x_length` / `y_length` control input and output sequence lengths. If `x_length > y_length`, the model must downsample time internally (typically via `MaxPool1D`).

### 3. Create the model class

Subclass `CVKerasWrapper` (for Keras models) or `CVModel` (for non-Keras):

```python
from typing import ClassVar, List, Tuple
from pathlib import Path
import keras
from keras import layers
import numpy as np

from pisces2.models.cv_keras_wrapper import CVKerasWrapper
from pisces2.masked_metrics import MaskedFocalLoss, MaskedClassAccuracy
from pisces2.constants import get_class_names

class MyModel(CVKerasWrapper):
    config_class: ClassVar = MyModelConfig
    backend: ClassVar[str] = "keras"

    def __init__(self, config: MyModelConfig):
        super().__init__(config)
        self.config = config
        # Store whatever you need from config
        self.model: keras.Model | None = None

    def _build_model(self, input_shape: Tuple[int, ...]) -> keras.Model:
        """Build and return a Keras Functional model."""
        inputs = keras.Input(shape=input_shape)
        # ... your architecture ...
        outputs = layers.Dense(self.config.num_classes)(x)
        return keras.Model(inputs=inputs, outputs=outputs)

    def returns_logits(self) -> bool:
        return self.config.returns_logits

    def _compile_model(self, initial_lr: float = 0.001, weight_decay: float = 1e-5):
        """Compile with masked loss and per-class accuracy metrics."""
        class_names = get_class_names(self.config.num_classes)
        self.model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=initial_lr, weight_decay=weight_decay
            ),
            loss=MaskedFocalLoss(num_classes=self.config.num_classes),
            metrics=[
                MaskedClassAccuracy(class_idx=i, class_name=name, num_classes=self.config.num_classes)
                for i, name in enumerate(class_names)
            ],
        )

    def train_with_callbacks(
        self,
        train_x, train_y, val_x, val_y,
        initial_lr, weight_decay, epochs, batch_size,
        callbacks: List[keras.callbacks.Callback],
        checkpoint_path: Path | None = None,
        train_verbose: int = 1,
        fit_seed: int | None = None,
    ):
        if self.model is None:
            self.model = self._build_model(train_x.shape[1:])
        self._compile_model(initial_lr=initial_lr, weight_decay=weight_decay)

        validation_data = (val_x, val_y) if val_x is not None else None
        callbacks_list = list(callbacks)
        if checkpoint_path is not None:
            callbacks_list.append(
                keras.callbacks.ModelCheckpoint(
                    filepath=checkpoint_path, save_best_only=True, monitor="val_loss"
                )
            )

        history = self.model.fit(
            train_x, train_y,
            epochs=epochs, batch_size=batch_size,
            validation_data=validation_data,
            verbose=train_verbose,
            callbacks=callbacks_list,
        )

        if checkpoint_path is not None:
            self.model.load_weights(checkpoint_path)
        return history
```

The methods that matter:

| Method | Purpose |
|---|---|
| `_build_model(input_shape)` | Construct and return the Keras model. Called lazily on first train/infer. |
| `train_with_callbacks(...)` | Full training loop. Must handle compilation, checkpointing, and validation. |
| `returns_logits()` | Tell the orchestrator whether outputs are raw logits or probabilities. |
| `_compile_model(...)` | Set up optimizer, loss, and metrics. Called by `train_with_callbacks`. |

`CVKerasWrapper` already provides `save_weights_to_directory`, `load_weights_from_directory`,
`infer`, and `is_trained` — you don't need to implement these for Keras models.

### 4. Register the config

In `src/pisces2/configuration/__init__.py`:

```python
# Add the import
from pisces2.models.my_model import MyModelConfig

# Add a branch in get_config_by_name()
def get_config_by_name(model_name: str):
    model_name = model_name.lower()
    # ... existing entries ...
    if model_name == "my_model":
        return MyModelConfig
    # ...
```

### 5. Use it

Create a JSON config file:

```json
{
  "model_config": {
    "name": "my_model",
    "num_classes": 2,
    "hidden_dim": 128,
    "dropout": 0.2
  },
  "cv_config": {
    "training_sets": ["walch_et_al"],
    "testing_sets": ["dreamt"],
    "cv_type": "LOO"
  },
  "training_config": {
    "epochs": 50,
    "batch_size": 16,
    "learning_rate": 0.001
  }
}
```

Run it:

```shell
python run_config.py -j my_experiment.json
```

### Existing models as references

| Model | File | Good example for... |
|---|---|---|
| `TwoPathSleepModel` | `conv_models.py` | Convolutional architecture, TFLite export |
| `TransformerModel` | `transformer_model.py` | Custom layers, learning rate warmup |
| `SEResUNetModel` | `se_unet.py` | Encoder-decoder with skip connections |
| `LocalGlobalLSTM` | `weaver_lstm.py` | Recurrent architecture |
| `RandomForestModel` | `random_forests.py` | Non-Keras model (subclasses `CVModel` directly) |
