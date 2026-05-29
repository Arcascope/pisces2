#!/usr/bin/env python3
"""
Quick test script for Spectral U-Net Transformer model.

Tests:
1. Model instantiation from config
2. Model building with dummy input
3. Forward pass with dummy data
4. Config serialization/deserialization
"""

import numpy as np
from pisces2.models.spectral_unet_transformer import SpectralUNetTransformerConfig


def _make_small_model():
    config = SpectralUNetTransformerConfig(
        name="sunet_transformer",
        num_classes=4,
        d_model=64,  # Small for testing
        n_levels=3,
        layers_per_level=1,
        num_heads=4,
        bidirectional=True,
        dropout=0.1,
        x_length=1024,
        y_length=1024,
    )

    return config.make_model()


def test_model_instantiation():
    """Test that model can be instantiated from config."""
    print("=" * 60)
    print("Test 1: Model Instantiation")
    print("=" * 60)

    model = _make_small_model()
    print(f"✓ Model instantiated: {type(model).__name__}")
    print(f"  - num_classes: {model.num_classes}")
    print(f"  - d_model: {model.d_model}")
    print(f"  - n_levels: {model.n_levels}")
    print(f"  - bidirectional: {model.bidirectional}")


def test_forward_pass():
    """Test forward pass with dummy data."""
    print("\n" + "=" * 60)
    print("Test 2: Forward Pass")
    print("=" * 60)

    model = _make_small_model()

    # Create dummy spectrogram data
    # (batch_size, time_steps, freq_bins)
    B, T, F = 2, 128, 97  # Small for testing
    dummy_input = np.random.randn(B, T, F).astype(np.float32)

    print(f"Input shape: {dummy_input.shape}")

    # Run inference
    output = model.infer(dummy_input)

    print(f"Output shape: {output.shape}")
    print(f"Expected shape: ({B}, {T}, {model.num_classes})")

    assert output.shape == (B, T, model.num_classes), \
        f"Output shape mismatch: {output.shape} != ({B}, {T}, {model.num_classes})"

    print("✓ Forward pass successful")

    # Check output range (should be logits)
    output_np = np.array(output)
    print(f"  - Output range: [{output_np.min():.3f}, {output_np.max():.3f}]")
    print(f"  - Output mean: {output_np.mean():.3f}")



def test_config_serialization(tmp_path):
    """Test config serialization and deserialization."""
    print("\n" + "=" * 60)
    print("Test 3: Config Serialization")
    print("=" * 60)

    # Create original config
    config1 = SpectralUNetTransformerConfig(
        name="sunet_transformer",
        num_classes=4,
        d_model=128,
        n_levels=4,
        bidirectional=True,
        local_window=None,
    )

    # Save to JSON
    config_path = tmp_path / "test_config.json"
    config1.to_json(config_path)
    print(f"✓ Config saved to {config_path}")

    # Load from JSON
    config2 = SpectralUNetTransformerConfig.from_json(config_path)
    print(f"✓ Config loaded from {config_path}")

    # Compare
    assert config1.to_dict() == config2.to_dict(), "Configs don't match after serialization"
    print("✓ Configs match after round-trip")


def test_different_attention_types():
    """Test different attention configurations."""
    print("\n" + "=" * 60)
    print("Test 4: Different Attention Types")
    print("=" * 60)

    B, T, F = 2, 64, 97
    dummy_input = np.random.randn(B, T, F).astype(np.float32)

    configs = [
        ("Bidirectional Causal", {"bidirectional": True, "local_window": None}),
        ("Local Windowed", {"bidirectional": False, "local_window": 16}),
        ("Global", {"bidirectional": False, "local_window": None}),
    ]

    for name, attention_kwargs in configs:
        print(f"\n{name}:")
        config = SpectralUNetTransformerConfig(
            name="sunet_transformer",
            num_classes=4,
            d_model=64,
            n_levels=2,
            layers_per_level=1,
            num_heads=4,
            x_length=1024,
            y_length=1024,
            **attention_kwargs
        )

        model = config.make_model()
        output = model.infer(dummy_input)

        print(f"  ✓ Output shape: {output.shape}")
        assert output.shape == (B, T, 4), f"Shape mismatch for {name}"


def test_model_summary():
    """Print model summary."""
    print("\n" + "=" * 60)
    print("Test 5: Model Summary")
    print("=" * 60)

    config = SpectralUNetTransformerConfig(
        name="sunet_transformer",
        num_classes=4,
        d_model=128,
        n_levels=4,
        layers_per_level=2,
        num_heads=4,
        bidirectional=True,
    )

    model = config.make_model()

    # Build model with dummy input to get summary
    dummy_input = np.random.randn(1, 128, 97).astype(np.float32)
    _ = model.infer(dummy_input)

    if model.model is not None:
        print("\nModel Architecture:")
        model.model.summary()

        # Count parameters
        total_params = model.model.count_params()
        print(f"\n✓ Total parameters: {total_params:,}")
    else:
        print("Model not built yet")
