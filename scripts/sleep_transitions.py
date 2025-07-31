import tensorflow as tf
import keras

@tf.function
def viterbi_decode(emission_logits, transition_logits):
    """
    Custom Viterbi decoding for sleep stages
    emission_logits: (B, T, N) - log probabilities from network
    transition_logits: (N, N) - log transition probabilities
    """
    batch_size = tf.shape(emission_logits)[0]
    seq_length = tf.shape(emission_logits)[1]
    num_states = tf.shape(emission_logits)[2]
    
    # Initialize Viterbi tables
    viterbi_vars = tf.TensorArray(tf.float32, size=seq_length)
    path_indices = tf.TensorArray(tf.int32, size=seq_length)
    
    # Initialize t=0
    viterbi_vars = viterbi_vars.write(0, emission_logits[:, 0])  # (B, N)
    
    # Forward pass
    for t in tf.range(1, seq_length):
        # Previous scores + transition scores: (B, N, 1) + (N, N) -> (B, N, N)
        prev_scores = tf.expand_dims(viterbi_vars.read(t-1), -1)  # (B, N, 1)
        trans_scores = prev_scores + transition_logits  # (B, N, N)
        
        # Best previous state for each current state
        best_prev_states = tf.argmax(trans_scores, axis=1)  # (B, N)
        best_scores = tf.reduce_max(trans_scores, axis=1)  # (B, N)
        
        # Add emission scores
        current_scores = best_scores + emission_logits[:, t]  # (B, N)
        
        viterbi_vars = viterbi_vars.write(t, current_scores)
        path_indices = path_indices.write(t, best_prev_states)
    
    # Backward pass - reconstruct best path
    paths = tf.TensorArray(tf.int32, size=seq_length)
    
    # Best final state
    final_scores = viterbi_vars.read(seq_length - 1)
    best_final_state = tf.argmax(final_scores, axis=1)  # (B,)
    paths = paths.write(seq_length - 1, best_final_state)
    
    # Backtrack
    for t in tf.range(seq_length - 2, -1, -1):
        prev_state_indices = path_indices.read(t + 1)  # (B, N)
        current_states = paths.read(t + 1)  # (B,)
        
        # Gather the best previous states
        batch_indices = tf.range(batch_size)
        gather_indices = tf.stack([batch_indices, current_states], axis=1)
        prev_states = tf.gather_nd(prev_state_indices, gather_indices)
        
        paths = paths.write(t, prev_states)
    
    return tf.transpose(paths.stack(), [1, 0])  # (B, T)

class SleepViterbiLayer(keras.layers.Layer):
    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        
        # Learnable transition matrix (log space)
        self.transition_logits = self.add_weight(
            shape=(num_classes, num_classes),
            initializer='zeros',
            trainable=True,
            name='transition_logits'
        )
    
    def build(self, input_shape):
        # Initialize with physiological constraints
        # Higher values = more likely transitions
        init_transitions = tf.constant([
            [2.0,  1.0, -3.0,  0.0],  # From Wake
            [0.5,  2.0,  1.0,  0.5],  # From N1+2  
            [-4.0, 1.5,  2.0, -2.0],  # From N3
            [0.0,  1.0, -2.0,  1.5]   # From REM
        ], dtype=tf.float32)
        
        self.transition_logits.assign(init_transitions)
        super().build(input_shape)
    
    def call(self, emission_logits, training=False):
        if training:
            # During training, use soft probabilities for differentiability
            return tf.nn.softmax(emission_logits)
        else:
            # During inference, use Viterbi decoding
            decoded_sequences = viterbi_decode(emission_logits, self.transition_logits)
            return tf.one_hot(decoded_sequences, self.num_classes)

class PhysiologicalSleepModel(keras.Model):
    def __init__(self, num_classes=4, **kwargs):
        super().__init__(**kwargs)
        
        # Your existing Conv1D backbone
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
        
        # State transition modeling
        self.transition_lstm = keras.layers.LSTM(32, return_sequences=True)
        
        # Conv1D output heads (not Dense!)
        self.emission_head = keras.layers.Conv1D(
            num_classes, kernel_size=1, activation=None, padding='same'
        )
        
        self.transition_head = keras.layers.Conv1D(
            num_classes * num_classes, kernel_size=1, activation=None, padding='same'
        )
        
        self.viterbi_layer = SleepViterbiLayer(num_classes)
        
    def call(self, inputs, training=False):
        # Feature extraction
        x = inputs
        for layer in self.conv_layers:
            x = layer(x, training=training)
        
        # Temporal modeling
        temporal_features = self.transition_lstm(x, training=training)
        
        # Emission scores
        emission_logits = self.emission_head(x)  # (B, T, N)
        
        # Transition scores (for training loss)
        transition_logits = self.transition_head(temporal_features)  # (B, T, N²)
        transition_logits = tf.reshape(
            transition_logits, 
            (-1, tf.shape(transition_logits)[1], 4, 4)
        )
        
        # Apply Viterbi decoding
        decoded_probs = self.viterbi_layer(emission_logits, training=training)
        
        return {
            'predictions': decoded_probs,
            'emission_logits': emission_logits,
            'transition_logits': transition_logits
        }