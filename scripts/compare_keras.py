import keras
import numpy as np

def compare_keras_models(model1_path, model2_path):
    """Compare two keras models to identify differences in architecture and weights."""
    
    # Load models
    model1 = keras.models.load_model(model1_path, compile=False)
    model2 = keras.models.load_model(model2_path, compile=False)
    
    print("=" * 60)
    print("MODEL ARCHITECTURE COMPARISON")
    print("=" * 60)
    
    # Compare architectures
    print(f"\nModel 1 layers: {len(model1.layers)}")
    print(f"Model 2 layers: {len(model2.layers)}")
    
    # Compare layer-by-layer
    print("\n" + "-" * 40)
    print("LAYER-BY-LAYER COMPARISON")
    print("-" * 40)
    
    for i, (layer1, layer2) in enumerate(zip(model1.layers, model2.layers)):
        print(f"\nLayer {i}:")
        print(f"  Type: {layer1.__class__.__name__} vs {layer2.__class__.__name__}")
        print(f"  Name: {layer1.name} vs {layer2.name}")
        
        if hasattr(layer1, 'units') and hasattr(layer2, 'units'):
            print(f"  Units: {layer1.units} vs {layer2.units}")
        
        if hasattr(layer1, 'filters') and hasattr(layer2, 'filters'):
            print(f"  Filters: {layer1.filters} vs {layer2.filters}")
            
        if hasattr(layer1, 'kernel_size') and hasattr(layer2, 'kernel_size'):
            print(f"  Kernel size: {layer1.kernel_size} vs {layer2.kernel_size}")
    
    print("\n" + "=" * 60)
    print("WEIGHT COMPARISON")
    print("=" * 60)
    
    # Compare weights
    total_diff = 0
    layer_diffs = []
    
    for i, (layer1, layer2) in enumerate(zip(model1.layers, model2.layers)):
        weights1 = layer1.get_weights()
        weights2 = layer2.get_weights()
        
        if len(weights1) > 0 and len(weights2) > 0:
            layer_diff = 0
            weight_stats = []
            
            for w1, w2 in zip(weights1, weights2):
                if w1.shape == w2.shape:
                    diff = np.abs(w1 - w2)
                    mean_diff = np.mean(diff)
                    max_diff = np.max(diff)
                    rel_diff = np.mean(np.abs((w1 - w2) / (np.abs(w1) + 1e-8)))
                    
                    weight_stats.append({
                        'mean_diff': mean_diff,
                        'max_diff': max_diff,
                        'rel_diff': rel_diff,
                        'shape': w1.shape
                    })
                    layer_diff += mean_diff
                else:
                    print(f"  Layer {i} ({layer1.name}): Shape mismatch! {w1.shape} vs {w2.shape}")
            
            if weight_stats:
                print(f"\nLayer {i} ({layer1.name}):")
                for j, stats in enumerate(weight_stats):
                    weight_type = "kernel" if j == 0 else "bias" if j == 1 else f"weight_{j}"
                    print(f"  {weight_type} {stats['shape']}:")
                    print(f"    Mean absolute diff: {stats['mean_diff']:.6f}")
                    print(f"    Max absolute diff:  {stats['max_diff']:.6f}")
                    print(f"    Mean relative diff: {stats['rel_diff']:.4%}")
                
                layer_diffs.append((layer1.name, layer_diff))
                total_diff += layer_diff
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    # Summary statistics
    print(f"\nTotal mean difference across all weights: {total_diff:.6f}")
    
    # Find layers with biggest differences
    layer_diffs.sort(key=lambda x: x[1], reverse=True)
    print("\nTop 5 layers with largest weight differences:")
    for name, diff in layer_diffs[:5]:
        print(f"  {name}: {diff:.6f}")
    
    # Check if models are identical
    if total_diff < 1e-6:
        print("\n⚠️  Models appear to be IDENTICAL (differences < 1e-6)")
    elif total_diff < 1e-3:
        print("\n⚠️  Models are VERY SIMILAR (differences < 1e-3)")
    else:
        print(f"\n⚠️  Models are DIFFERENT (total diff: {total_diff:.6f})")
    
    return model1, model2, total_diff

# Example usage:
if __name__ == "__main__":
    # Replace with your actual file paths
    model1_path = "model_version1.keras"
    model2_path = "model_version2.keras"
    
    try:
        m1, m2, diff = compare_keras_models(model1_path, model2_path)
        
        # Additional checks you can do:
        print("\n" + "=" * 60)
        print("ADDITIONAL CHECKS")
        print("=" * 60)
        
        # Check total parameters
        params1 = m1.count_params()
        params2 = m2.count_params()
        print(f"\nTotal parameters: {params1:,} vs {params2:,}")
        
        # Test with dummy input
        dummy_input = np.random.randn(1, 2048, 5).astype(np.float32)
        out1 = m1(dummy_input, training=False)
        out2 = m2(dummy_input, training=False)
        
        print(f"\nOutput shape: {out1.shape} vs {out2.shape}")
        print(f"Output difference: {np.mean(np.abs(out1 - out2)):.6f}")
        
    except Exception as e:
        print(f"Error comparing models: {e}")