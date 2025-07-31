import tensorflow as tf
import numpy as np
import keras

# ECC-inspired loss components
class PhysiologicalLoss:
    def __init__(self, num_classes=4, focal_gamma=2.0, 
                 transition_weight=0.3, syndrome_weight=0.1):
        self.num_classes = num_classes
        self.focal_gamma = focal_gamma
        self.transition_weight = transition_weight
        self.syndrome_weight = syndrome_weight
        
        # Create flexible physiological transition penalties based on num_classes
        if num_classes == 2:
            # Wake/Sleep
            self.physio_penalties = tf.constant([
                [0.0, 2.0],  # From Wake
                [3.0, 0.0]   # From Sleep: penalize direct to Wake
            ], dtype=tf.float32)
            self.syndrome_penalties = {
                (1, 0): 5.0,  # Sleep → Wake: discouraged
            }
        elif num_classes == 3:
            # Wake/NREM/REM
            self.physio_penalties = tf.constant([
                [0.0, 1.0, 2.0],  # From Wake
                [2.0, 0.0, 1.0],  # From NREM
                [1.0, 1.0, 0.0]   # From REM
            ], dtype=tf.float32)
            self.syndrome_penalties = {
                (1, 0): 3.0,  # NREM → Wake
                (2, 0): 5.0,  # REM → Wake
            }
        elif num_classes == 4:
            # Wake/N1+2/N3/REM
            self.physio_penalties = tf.constant([
                [0.0, 1.0, 5.0, 2.0],  # From Wake: penalize direct to N3
                [1.0, 0.0, 1.0, 1.0],  # From N1+2: all transitions reasonable
                [8.0, 1.0, 0.0, 6.0],  # From N3: heavily penalize direct to Wake/REM
                [2.0, 1.0, 4.0, 0.0]   # From REM: penalize direct to N3
            ], dtype=tf.float32)
            self.syndrome_penalties = {
                (2, 0): 10.0,  # N3 → Wake: very forbidden
                (3, 2): 5.0,   # REM → N3: moderately forbidden  
                (0, 2): 3.0,   # Wake → N3: should be discouraged
                (2, 3): 2.0,   # N3 → REM: possible but rare
            }
        else:
            # Default: uniform penalties for other class counts
            self.physio_penalties = tf.ones((num_classes, num_classes), dtype=tf.float32)
            self.syndrome_penalties = {}
    
    def masked_focal_loss(self, y_true, y_pred):
        """Focal loss component with masking support"""
        # Handle masking (assuming -1 or similar for masked values)
        mask = tf.cast(y_true >= 0, tf.float32)
        
        # Convert to one-hot, handling masked values
        y_true_clean = tf.where(y_true >= 0, y_true, 0)
        y_true_oh = tf.one_hot(y_true_clean, depth=self.num_classes)
        
        # Clip predictions for numerical stability
        epsilon = 1e-7
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        
        # Focal loss computation
        ce_loss = -tf.reduce_sum(y_true_oh * tf.math.log(y_pred), axis=-1)
        focal_weight = tf.reduce_sum(y_true_oh * tf.pow(1 - y_pred, self.focal_gamma), axis=-1)
        focal_loss = focal_weight * ce_loss
        
        # Apply mask
        masked_loss = focal_loss * mask
        return tf.reduce_sum(masked_loss) / (tf.reduce_sum(mask) + epsilon)
    
    def physiological_transition_loss(self, y_true, y_pred):
        """Penalize physiologically impossible transitions"""
        seq_length = tf.shape(y_pred)[1]
        
        # Use tf.cond instead of Python if
        return tf.cond(
            seq_length <= 1,
            lambda: 0.0,
            lambda: self._compute_transition_loss(y_true, y_pred)
        )
    
    def _compute_transition_loss(self, y_true, y_pred):
        """Helper function to compute transition loss"""
        # Get current and next predictions
        pred_current = y_pred[:, :-1]  # (B, T-1, N)
        pred_next = y_pred[:, 1:]      # (B, T-1, N)
        
        # Compute transition probabilities P(current) * P(next)
        # Shape: (B, T-1, N, N) where [:,:,i,j] = P(state i) * P(state j)
        transition_probs = tf.expand_dims(pred_current, -1) * tf.expand_dims(pred_next, -2)
        
        # Apply penalty matrix
        penalties = tf.reduce_sum(transition_probs * self.physio_penalties, axis=[2, 3])
        
        # Mask invalid timesteps
        mask = tf.cast(y_true[:, :-1] >= 0, tf.float32) * tf.cast(y_true[:, 1:] >= 0, tf.float32)
        masked_penalties = penalties * mask
        
        return tf.reduce_sum(masked_penalties) / (tf.reduce_sum(mask) + 1e-7)
    
    def syndrome_loss(self, y_true, y_pred):
        """ECC-inspired syndrome detection for forbidden transitions"""
        seq_length = tf.shape(y_pred)[1]
        
        # Use tf.cond instead of Python if
        return tf.cond(
            seq_length <= 1,
            lambda: 0.0,
            lambda: self._compute_syndrome_loss(y_true, y_pred)
        )
    
    def _compute_syndrome_loss(self, y_true, y_pred):
        """Helper function to compute syndrome loss"""
        syndrome_loss = 0.0
        seq_length = tf.shape(y_pred)[1]
        
        # Get predicted states (hard assignment for syndrome detection)
        pred_states = tf.argmax(y_pred, axis=-1)  # (B, T)
        
        # Check each forbidden syndrome using tf.function compatible loops
        for (forbidden_from, forbidden_to), penalty in self.syndrome_penalties.items():
            # Vectorized approach instead of Python loop over timesteps
            current_states = pred_states[:, :-1]  # (B, T-1)
            next_states = pred_states[:, 1:]      # (B, T-1)
            
            # Check violations for this syndrome across all timesteps
            violation_mask = tf.cast(
                (current_states == forbidden_from) & (next_states == forbidden_to),
                tf.float32
            )
            
            # Apply masking for valid timesteps
            time_mask = (tf.cast(y_true[:, :-1] >= 0, tf.float32) * 
                        tf.cast(y_true[:, 1:] >= 0, tf.float32))
            masked_violations = violation_mask * time_mask
            
            syndrome_loss += penalty * tf.reduce_mean(masked_violations)
        
        return syndrome_loss
    
    def __call__(self, y_true, model_outputs):
        """Combined loss function"""
        if isinstance(model_outputs, dict):
            y_pred = model_outputs['predictions']
        else:
            y_pred = model_outputs
            
        # Primary focal loss
        focal_loss = self.masked_focal_loss(y_true, y_pred)
        
        # Transition regularization
        transition_loss = self.physiological_transition_loss(y_true, y_pred)
        
        # Syndrome detection
        syndrome_loss = self.syndrome_loss(y_true, y_pred)
        
        total_loss = (focal_loss + 
                     self.transition_weight * transition_loss + 
                     self.syndrome_weight * syndrome_loss)
        
        return total_loss

# Custom Viterbi layer (no TFA dependency)
@tf.function
def viterbi_decode(emission_logits, transition_logits):
    """Custom Viterbi decoding implementation"""
    batch_size = tf.shape(emission_logits)[0]
    seq_length = tf.shape(emission_logits)[1]
    num_states = tf.shape(emission_logits)[2]
    
    # Initialize with correct dtypes
    viterbi_vars = tf.TensorArray(tf.float32, size=seq_length)
    path_indices = tf.TensorArray(tf.int32, size=seq_length)
    
    # t=0
    viterbi_vars = viterbi_vars.write(0, emission_logits[:, 0])
    
    # Forward pass
    for t in tf.range(1, seq_length):
        prev_scores = tf.expand_dims(viterbi_vars.read(t-1), -1)
        trans_scores = prev_scores + transition_logits
        
        # Fix dtype issue: cast to int32
        best_prev_states = tf.cast(tf.argmax(trans_scores, axis=1), tf.int32)
        best_scores = tf.reduce_max(trans_scores, axis=1)
        current_scores = best_scores + emission_logits[:, t]
        
        viterbi_vars = viterbi_vars.write(t, current_scores)
        path_indices = path_indices.write(t, best_prev_states)
    
    # Backward pass
    paths = tf.TensorArray(tf.int32, size=seq_length)
    final_scores = viterbi_vars.read(seq_length - 1)
    # Fix dtype issue: cast to int32
    best_final_state = tf.cast(tf.argmax(final_scores, axis=1), tf.int32)
    paths = paths.write(seq_length - 1, best_final_state)
    
    for t in tf.range(seq_length - 2, -1, -1):
        prev_state_indices = path_indices.read(t + 1)
        current_states = paths.read(t + 1)
        
        batch_indices = tf.range(batch_size, dtype=tf.int32)
        gather_indices = tf.stack([batch_indices, current_states], axis=1)
        prev_states = tf.gather_nd(prev_state_indices, gather_indices)
        paths = paths.write(t, prev_states)
    
    return tf.transpose(paths.stack(), [1, 0])

class SleepViterbiLayer(keras.layers.Layer):
    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        
    def build(self, input_shape):
        # Create flexible transition matrix based on num_classes
        if self.num_classes == 2:
            # Wake/Sleep
            init_transitions = tf.constant([
                [2.0,  0.5],  # From Wake
                [-1.0, 2.0]   # From Sleep
            ], dtype=tf.float32)
        elif self.num_classes == 3:
            # Wake/NREM/REM  
            init_transitions = tf.constant([
                [2.0,  1.0,  0.0],  # From Wake
                [0.5,  2.0,  1.0],  # From NREM
                [0.0,  1.0,  1.5]   # From REM
            ], dtype=tf.float32)
        elif self.num_classes == 4:
            # Wake/N1+2/N3/REM
            init_transitions = tf.constant([
                [2.0,  1.0, -3.0,  0.0],  # From Wake
                [0.5,  2.0,  1.0,  0.5],  # From N1+2  
                [-4.0, 1.5,  2.0, -2.0],  # From N3
                [0.0,  1.0, -2.0,  1.5]   # From REM
            ], dtype=tf.float32)
        else:
            # Default: identity-like matrix for other class counts
            init_transitions = tf.eye(self.num_classes, dtype=tf.float32) * 2.0
        
        self.transition_logits = self.add_weight(
            shape=(self.num_classes, self.num_classes),
            initializer='zeros',
            trainable=True,
            name='transition_logits'
        )
        self.transition_logits.assign(init_transitions)
        super().build(input_shape)
    
    def call(self, emission_logits, training=False):
        if training:
            # Soft probabilities during training
            return tf.nn.softmax(emission_logits)
        else:
            # Viterbi decoding during inference
            decoded_sequences = viterbi_decode(emission_logits, self.transition_logits)
            return tf.one_hot(decoded_sequences, self.num_classes)

class PhysiologicalSleepModel(keras.Model):
    def __init__(self, num_classes=4, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        
        # Conv1D backbone
        self.conv_layers = [
            keras.layers.Conv1D(64, 3, padding='same'),
            keras.layers.BatchNormalization(),
            keras.layers.LeakyReLU(),
            keras.layers.Conv1D(128, 3, padding='same'),
            keras.layers.BatchNormalization(),
            keras.layers.LeakyReLU(),
            keras.layers.Conv1D(64, 3, padding='same'),
            keras.layers.BatchNormalization(),
            keras.layers.LeakyReLU(),
        ]
        
        # Output head (Conv1D instead of Dense)
        self.emission_head = keras.layers.Conv1D(
            num_classes, kernel_size=1, activation=None, padding='same'
        )
        
        self.viterbi_layer = SleepViterbiLayer(num_classes)
    
    def build(self, input_shape):
        """Properly implement build method"""
        super().build(input_shape)
        
        # Build all layers
        for layer in self.conv_layers:
            if hasattr(layer, 'build'):
                if not layer.built:
                    layer.build(input_shape)
                # Update input_shape for next layer
                input_shape = layer.compute_output_shape(input_shape)
        
        # Build emission head
        if not self.emission_head.built:
            self.emission_head.build(input_shape)
        
        # Build viterbi layer
        emission_shape = self.emission_head.compute_output_shape(input_shape)
        if not self.viterbi_layer.built:
            self.viterbi_layer.build(emission_shape)
        
    def call(self, inputs, training=False):
        x = inputs
        for layer in self.conv_layers:
            x = layer(x, training=training)
        
        emission_logits = self.emission_head(x)
        predictions = self.viterbi_layer(emission_logits, training=training)
        
        return {
            'predictions': predictions,
            'emission_logits': emission_logits
        }

# Custom training step to handle dict outputs
class PhysiologicalSleepTrainer(PhysiologicalSleepModel):
    def __init__(self, num_classes=4, **kwargs):
        super().__init__(num_classes, **kwargs)
        self.loss_fn = PhysiologicalLoss(num_classes)
        
    def train_step(self, data):
        x, y = data
        
        with tf.GradientTape() as tape:
            outputs = self(x, training=True)
            loss = self.loss_fn(y, outputs)
        
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        # Update metrics using the modern API
        result = {'loss': loss}
        
        # Convert predictions to integer labels for metrics compatibility
        y_pred_int = tf.argmax(outputs['predictions'], axis=-1)
        
        # Use the current metrics API
        for metric in self.metrics:
            if hasattr(metric, 'update_state'):
                # Use integer predictions that match y shape
                metric.update_state(y, y_pred_int)
                result[metric.name] = metric.result()
            
        return result
    
    def test_step(self, data):
        x, y = data
        outputs = self(x, training=False)
        loss = self.loss_fn(y, outputs)
        
        # Update metrics using the modern API
        result = {'loss': loss}
        
        # Convert predictions to integer labels for metrics compatibility
        y_pred_int = tf.argmax(outputs['predictions'], axis=-1)
        
        # Use the current metrics API
        for metric in self.metrics:
            if hasattr(metric, 'update_state'):
                # Use integer predictions that match y shape
                metric.update_state(y, y_pred_int)
                result[metric.name] = metric.result()
            
        return result