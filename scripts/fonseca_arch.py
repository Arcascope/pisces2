import tensorflow as tf
import keras
from keras import layers
import numpy as np


def residual_block(x, units, name_prefix=""):
    """
    Residual block with 3 convolutional layers intertwined with dense layers.
    Architecture inferred from the paper description.
    """
    # Store input for skip connection
    shortcut = x
    
    # First conv layer
    x = layers.Conv1D(units, 3, padding='same', 
                       name=f'{name_prefix}_conv1')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn1')(x)
    x = layers.ReLU(name=f'{name_prefix}_relu1')(x)
    
    # Dense layer
    x = layers.Dense(units, name=f'{name_prefix}_dense1')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn2')(x)
    x = layers.ReLU(name=f'{name_prefix}_relu2')(x)
    
    # Second conv layer
    x = layers.Conv1D(units, 3, padding='same',
                       name=f'{name_prefix}_conv2')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn3')(x)
    x = layers.ReLU(name=f'{name_prefix}_relu3')(x)
    
    # Another dense layer
    x = layers.Dense(units, name=f'{name_prefix}_dense2')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn4')(x)
    x = layers.ReLU(name=f'{name_prefix}_relu4')(x)
    
    # Third conv layer
    x = layers.Conv1D(units, 3, padding='same',
                       name=f'{name_prefix}_conv3')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn5')(x)
    
    # Adjust shortcut dimensions if needed
    if shortcut.shape[-1] != units:
        shortcut = layers.Conv1D(units, 1, padding='same',
                                 name=f'{name_prefix}_shortcut')(shortcut)
    
    # Add skip connection
    x = layers.Add(name=f'{name_prefix}_add')([x, shortcut])
    x = layers.ReLU(name=f'{name_prefix}_relu_final')(x)
    
    return x


def create_ppg_sleep_model(
    ppg_sequence_length=3000,  # 10 Hz * 300 seconds (5 minutes)
    acc_sequence_length=10,    # 1 sample per 30s for 5 minutes
    num_classes=4              # W/N1+N2/N3/REM
):
    """
    Create the PPG-based sleep staging model following Fonseca et al. architecture.
    
    Parameters:
    -----------
    ppg_sequence_length : int
        Length of PPG instantaneous heart rate sequence (10 Hz sampling)
    acc_sequence_length : int
        Length of accelerometry activity counts sequence (1 sample per 30s)
    num_classes : int
        Number of sleep stage classes (4 for W/N1+N2/N3/REM)
    
    Returns:
    --------
    model : keras.Model
        Compiled model ready for training
    """
    
    # PPG Branch (Instantaneous Heart Rate)
    ppg_input = layers.Input(shape=(ppg_sequence_length, 1), 
                            name='ppg_input')
    
    # Extract instantaneous heart rate features (Box 1 in paper)
    # This is represented as a processing layer in the figure
    x_ppg = ppg_input
    x_ppg = layers.BatchNormalization(name='ppg_bn')(x_ppg)
    
    # First 1D Convolution with kernel size 9 and stride 5
    x_ppg = layers.Conv1D(64, kernel_size=9, strides=5, 
                          padding='same', name='ppg_conv1')(x_ppg)
    x_ppg = layers.ReLU(name='ppg_relu1')(x_ppg)
    
    # Series of residual blocks with max pooling
    # Residual block with 24 units
    x_ppg = residual_block(x_ppg, 24, name_prefix='ppg_res1')
    x_ppg = layers.MaxPooling1D(pool_size=5, name='ppg_pool1')(x_ppg)
    
    # Residual block with 48 units
    x_ppg = residual_block(x_ppg, 48, name_prefix='ppg_res2')
    x_ppg = layers.MaxPooling1D(pool_size=3, name='ppg_pool2')(x_ppg)
    
    # Residual block with 64 units
    x_ppg = residual_block(x_ppg, 64, name_prefix='ppg_res3')
    x_ppg = layers.MaxPooling1D(pool_size=2, name='ppg_pool3')(x_ppg)
    
    # Residual block with 91 units
    x_ppg = residual_block(x_ppg, 91, name_prefix='ppg_res4')
    x_ppg = layers.MaxPooling1D(pool_size=2, name='ppg_pool4')(x_ppg)
    
    # Store intermediate features for skip connections
    skip_features = []
    
    # Extract skip connection features (237 features per 30s as shown in figure)
    skip_features.append(layers.GlobalMaxPooling1D()(x_ppg))
    
    # Continue processing main branch
    x_ppg_main = layers.MaxPooling1D(pool_size=2, name='ppg_pool5')(x_ppg)
    
    # Accelerometry Branch (Activity Counts)
    acc_input = layers.Input(shape=(acc_sequence_length, 1), 
                            name='acc_input')
    
    # Activity counts processing (Box 2 in paper)
    x_acc = acc_input
    x_acc = layers.BatchNormalization(name='acc_bn')(x_acc)
    
    # Max pooling to get features
    x_acc = layers.Dense(8, name='acc_dense1')(x_acc)
    x_acc = layers.MaxPooling1D(pool_size=2, name='acc_pool1')(x_acc)
    
    # Concatenate PPG and accelerometry features
    x_concat1 = layers.Concatenate(name='concat1')([
        layers.Flatten()(x_ppg_main),
        layers.Flatten()(x_acc)
    ])
    
    # Dense layers after first concatenation
    x_dense = layers.Dense(192, name='dense1')(x_concat1)
    x_dense = layers.ReLU(name='dense1_relu')(x_dense)
    x_dense = layers.Dense(64, name='dense2')(x_dense)
    x_dense = layers.ReLU(name='dense2_relu')(x_dense)
    
    # Concatenate with skip connections
    if skip_features:
        x_concat2 = layers.Concatenate(name='concat2')([
            x_dense,
            *skip_features
        ])
    else:
        x_concat2 = x_dense
    
    # More dense layers (Box 3 in paper)
    x_final = layers.Dense(64, name='dense3')(x_concat2)
    x_final = layers.ReLU(name='dense3_relu')(x_final)
    x_final = layers.Dense(16, name='dense4')(x_final)
    x_final = layers.ReLU(name='dense4_relu')(x_final)
    
    # Reshape for bidirectional GRU processing
    # We need to add a time dimension for the GRU layers
    x_final = layers.Reshape((-1, 16), name='reshape_for_gru')(x_final)
    
    # Three bidirectional GRU layers (paper mentions these as key components)
    x_gru = layers.Bidirectional(
        layers.GRU(32, return_sequences=True),
        name='bi_gru1'
    )(x_final)
    
    x_gru = layers.Bidirectional(
        layers.GRU(32, return_sequences=True),
        name='bi_gru2'
    )(x_gru)
    
    x_gru = layers.Bidirectional(
        layers.GRU(32, return_sequences=False),
        name='bi_gru3'
    )(x_gru)
    
    # Final dense layers
    x_output = layers.Dense(64, name='dense5')(x_gru)
    x_output = layers.ReLU(name='dense5_relu')(x_output)
    x_output = layers.Dense(64, name='dense6')(x_output)
    x_output = layers.ReLU(name='dense6_relu')(x_output)
    
    # Output layer with softmax activation
    output = layers.Dense(num_classes, activation='softmax', 
                         name='sleep_stage_probabilities')(x_output)
    
    # Create model
    model = keras.Model(
        inputs=[ppg_input, acc_input],
        outputs=output,
        name='PPG_Sleep_Staging_Model'
    )
    
    return model


def compile_model(model, learning_rate=1e-4):
    """
    Compile the model with appropriate optimizer and loss function.
    
    Parameters:
    -----------
    model : keras.Model
        The model to compile
    learning_rate : float
        Learning rate for the optimizer
    
    Returns:
    --------
    model : keras.Model
        Compiled model
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=2)]
    )
    return model


def create_personalization_model(base_model, fine_tune_layers=None):
    """
    Create a personalization-ready version of the model with specific layers
    set to be trainable for fine-tuning (as described in the paper).
    
    Parameters:
    -----------
    base_model : keras.Model
        Pre-trained base model
    fine_tune_layers : list or None
        List of layer names to fine-tune. If None, uses paper's specification
    
    Returns:
    --------
    model : keras.Model
        Model ready for personalization
    """
    # According to the paper, they fine-tune:
    # - PPG and accelerometry input layers
    # - Batch normalization layers associated with inputs
    # - First convolutional layer
    # - All final layers after concatenation (5 dense + 3 bi-GRU layers)
    
    if fine_tune_layers is None:
        # Layer names to fine-tune based on paper
        fine_tune_layers = [
            'ppg_bn', 'ppg_conv1',  # PPG input processing
            'acc_bn', 'acc_dense1',  # Accelerometry input processing
            'dense1', 'dense2', 'dense3', 'dense4', 'dense5', 'dense6',  # Dense layers
            'bi_gru1', 'bi_gru2', 'bi_gru3',  # Bidirectional GRU layers
            'sleep_stage_probabilities'  # Output layer
        ]
    
    # First, set all layers to non-trainable
    for layer in base_model.layers:
        layer.trainable = False
    
    # Then, set specific layers to trainable for fine-tuning
    for layer in base_model.layers:
        if layer.name in fine_tune_layers:
            layer.trainable = True
            print(f"Layer '{layer.name}' set to trainable for fine-tuning")
    
    return base_model


# Example usage and testing
if __name__ == "__main__":
    n_seconds_data = 8 * 60 * 60
    ppg_hz = 10 # 10x per second
    acc_hz = 1/30 # every 30 seconds
    # n_ppg = int(n_seconds_data * ppg_hz)
    n_acc = int(n_seconds_data * acc_hz)
    n_ppg = n_acc
    # Create the model
    model = create_ppg_sleep_model(
        ppg_sequence_length=n_ppg,
        acc_sequence_length=n_acc
    )
    
    # Compile the model
    model = compile_model(model)
    
    # Print model summary
    print("\n" + "="*50)
    print("PPG Sleep Staging Model Summary")
    print("="*50)
    model.summary()
    
    # Test with dummy data
    print("\n" + "="*50)
    print("Testing with dummy data...")
    print("="*50)
    
    # Create dummy input data
    batch_size = 50
    ppg_data = np.random.randn(batch_size, n_ppg, 1).astype(np.float32)
    acc_data = np.random.randn(batch_size, n_acc, 1).astype(np.float32)

    # Make a prediction
    predictions = model.predict([ppg_data, acc_data])
    print(f"Input shapes: PPG {ppg_data.shape}, ACC {acc_data.shape}")
    print(f"Output shape: {predictions.shape}")
    print(f"Sample prediction: {predictions[0]}")
    print(f"Predicted class: {np.argmax(predictions[0])}")
    
    # Demonstrate personalization setup
    print("\n" + "="*50)
    print("Setting up model for personalization...")
    print("="*50)
    personalized_model = create_personalization_model(model)
    
    # Compile with lower learning rate for fine-tuning
    personalized_model = compile_model(personalized_model, learning_rate=5e-5)
    
    print("\nModel ready for personalization with fine-tuning!")
    
    # Count trainable parameters
    trainable_params = sum(count for count in 
                          [tf.keras.backend.count_params(w) for w in 
                           personalized_model.trainable_weights])
    total_params = personalized_model.count_params()
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Total parameters: {total_params:,}")
    print(f"Percentage trainable: {100 * trainable_params / total_params:.1f}%")