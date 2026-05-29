"""Tests for CVModel serialization (.pisces archive format)."""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from pisces2.models import (
    TwoPathSleepModel,
    TwoPathModelConfig,
    LocalGlobalLSTM,
    LocalGlobalLSTMConfig,
    EasyToClassifyWakeClassifier,
    EasyToClassifyWakeConfig,
    RandomForest,
    RandomForestConfig,
    TimePCAClassifier,
    TimePCAClassifierConfig,
    load_model,
)


class TestTwoPathSerialization(unittest.TestCase):
    def test_save_load_untrained(self):
        """Test saving and loading an untrained TwoPathSleepModel."""
        config = TwoPathModelConfig(name="2path", num_classes=2)
        model = TwoPathSleepModel(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            # Verify archive exists and is explorable
            self.assertTrue(filepath.exists())
            with zipfile.ZipFile(filepath, "r") as zf:
                names = zf.namelist()
                self.assertIn("metadata.json", names)

                # Check metadata
                metadata = json.loads(zf.read("metadata.json"))
                self.assertEqual(metadata["model_class"], "TwoPathSleepModel")
                self.assertEqual(metadata["backend"], "keras")

            # Load and verify config matches
            loaded = TwoPathSleepModel.loadz(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())

    def test_save_load_built(self):
        """Test saving and loading a built TwoPathSleepModel."""
        config = TwoPathModelConfig(name="2path", num_classes=2, x_length=2048, y_length=1024)
        model = TwoPathSleepModel(config=config)

        # Build the model with dummy data (batch, time, freq, channels)
        x = np.random.randn(2, 2048, 31, 1).astype(np.float32)

        original_output = model.infer(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            loaded = TwoPathSleepModel.loadz(filepath)
            loaded_output = loaded.infer(x)

            # Outputs should match
            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_generic_load_dispatches(self):
        """Test that load_model correctly dispatches to TwoPathSleepModel."""
        config = TwoPathModelConfig(name="2path", num_classes=2)
        model = TwoPathSleepModel(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            loaded = load_model(filepath)
            self.assertIsInstance(loaded, TwoPathSleepModel)

    def test_compiled_model_save_load(self):
        """Test saving and loading a compiled TwoPathSleepModel with custom metrics."""
        config = TwoPathModelConfig(name="2path", num_classes=2, x_length=256, y_length=128)
        model = TwoPathSleepModel(config=config)

        # Create dummy training data
        x = np.random.randn(4, 256, 31, 1).astype(np.float32)
        y = np.random.randint(0, 2, (4, 128)).astype(np.int32)

        # Train model (which builds and compiles it)
        model.train_with_callbacks(
            train_x=x,
            train_y=y,
            val_x=None,
            val_y=None,
            initial_lr=0.001,
            weight_decay=1e-5,
            epochs=1,
            batch_size=2,
            callbacks=[],
        )

        original_output = model.infer(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            # This should NOT fail (the original bug was deserialization failure)
            loaded = TwoPathSleepModel.loadz(filepath)
            loaded_output = loaded.infer(x)

            # Outputs should match
            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_model_summary_works(self):
        """Test that model.model.summary() works with shape information."""
        config = TwoPathModelConfig(name="2path", num_classes=2, x_length=256, y_length=128)
        model = TwoPathSleepModel(config=config)

        # Build model with input shape
        input_shape = (256, 31, 1)
        model.model = model._build_model(input_shape)

        # Capture summary output
        summary_output = io.StringIO()
        model.model.summary(print_fn=lambda x: summary_output.write(x + "\n"))
        summary_str = summary_output.getvalue()

        # Verify summary contains layer information
        self.assertIn("TwoPathSleepModel", summary_str)
        self.assertIn("input", summary_str.lower())


class TestLocalGlobalLSTMSerialization(unittest.TestCase):
    def test_save_load_untrained(self):
        """Test saving and loading an untrained LocalGlobalLSTM."""
        config = LocalGlobalLSTMConfig(name="lstm", num_classes=2)
        model = LocalGlobalLSTM(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            loaded = LocalGlobalLSTM.loadz(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())

    def test_save_load_trained(self):
        """Test saving and loading a built LocalGlobalLSTM."""
        config = LocalGlobalLSTMConfig(name="lstm", num_classes=2, x_length=128, y_length=64)
        model = LocalGlobalLSTM(config=config)

        # Build the model with dummy data
        x = np.random.randn(2, 128, 1).astype(np.float32)

        # Build model via _build_model
        original_output = model.infer(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            loaded = LocalGlobalLSTM.loadz(filepath)
            loaded_output = loaded.infer(x)

            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_generic_load_dispatches(self):
        """Test that load_model correctly dispatches to LocalGlobalLSTM."""
        config = LocalGlobalLSTMConfig(name="lstm", num_classes=2)
        model = LocalGlobalLSTM(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            loaded = load_model(filepath)
            self.assertIsInstance(loaded, LocalGlobalLSTM)

    def test_compiled_model_save_load(self):
        """Test saving and loading a compiled LocalGlobalLSTM with custom metrics."""
        config = LocalGlobalLSTMConfig(name="lstm", num_classes=2, x_length=128, y_length=64)
        model = LocalGlobalLSTM(config=config)

        # Create dummy training data
        x = np.random.randn(4, 128, 1).astype(np.float32)
        y = np.random.randint(0, 2, (4, 64)).astype(np.int32)

        # Train model (which builds and compiles it)
        model.train_with_callbacks(
            train_x=x,
            train_y=y,
            val_x=None,
            val_y=None,
            initial_lr=0.001,
            weight_decay=0.0,
            epochs=1,
            batch_size=2,
            callbacks=[],
        )

        original_output = model.infer(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            # This should NOT fail (the original bug was deserialization failure)
            loaded = LocalGlobalLSTM.loadz(filepath)
            loaded_output = loaded.infer(x)

            # Outputs should match
            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_model_summary_works(self):
        """Test that model.model.summary() works with shape information."""
        config = LocalGlobalLSTMConfig(name="lstm", num_classes=2, x_length=128, y_length=64)
        model = LocalGlobalLSTM(config=config)

        # Build model with input shape
        input_shape = (128, 1)
        model.model = model._build_model(input_shape)

        # Capture summary output
        summary_output = io.StringIO()
        model.model.summary(print_fn=lambda x: summary_output.write(x + "\n"))
        summary_str = summary_output.getvalue()

        # Verify summary contains layer information
        self.assertIn("LocalGlobalLSTM", summary_str)
        self.assertIn("input", summary_str.lower())


class TestEasyToClassifyWakeSerialization(unittest.TestCase):
    def test_save_load_untrained(self):
        """Test saving and loading an untrained EasyToClassifyWakeClassifier."""
        config = EasyToClassifyWakeConfig(name="etc", num_classes=2)
        model = EasyToClassifyWakeClassifier(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.zip"
            model.save(filepath)

            loaded = EasyToClassifyWakeClassifier.load(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())

    def test_save_load_built(self):
        """Test saving and loading a built EasyToClassifyWakeClassifier."""
        config = EasyToClassifyWakeConfig(name="etc", num_classes=2)
        model = EasyToClassifyWakeClassifier(config=config)

        # Build the model
        x = np.random.randn(2, 2880, 31).astype(np.float32)
        original_output = model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.zip"
            model.save(filepath)

            loaded = EasyToClassifyWakeClassifier.load(filepath)
            loaded_output = loaded(x)

            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_generic_load_dispatches(self):
        """Test that load_model correctly dispatches to EasyToClassifyWakeClassifier."""
        config = EasyToClassifyWakeConfig(name="etc", num_classes=2)
        model = EasyToClassifyWakeClassifier(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.zip"
            model.save(filepath)

            loaded = load_model(filepath)
            self.assertIsInstance(loaded, EasyToClassifyWakeClassifier)

    def test_compiled_model_save_load(self):
        """Test saving and loading a compiled LocalGlobalLSTM with custom metrics."""
        config = LocalGlobalLSTMConfig(name="lstm", num_classes=2, x_length=128, y_length=64)
        model = LocalGlobalLSTM(config=config)

        # Create dummy training data
        x = np.random.randn(4, 128, 1).astype(np.float32)
        y = np.random.randint(0, 2, (4, 64)).astype(np.int32)

        # Train model (which builds and compiles it)
        model.train_with_callbacks(
            train_x=x,
            train_y=y,
            val_x=None,
            val_y=None,
            initial_lr=0.001,
            weight_decay=0.0,
            epochs=1,
            batch_size=2,
            callbacks=[],
        )

        original_output = model.infer(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            # This should NOT fail (the original bug was deserialization failure)
            loaded = LocalGlobalLSTM.loadz(filepath)
            loaded_output = loaded.infer(x)

            # Outputs should match
            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_model_summary_works(self):
        """Test that model.model.summary() works with shape information."""
        config = LocalGlobalLSTMConfig(name="lstm", num_classes=2, x_length=128, y_length=64)
        model = LocalGlobalLSTM(config=config)

        # Build model with input shape
        input_shape = (128, 1)
        model.model = model._build_model(input_shape)

        # Capture summary output
        summary_output = io.StringIO()
        model.model.summary(print_fn=lambda x: summary_output.write(x + "\n"))
        summary_str = summary_output.getvalue()

        # Verify summary contains layer information
        self.assertIn("LocalGlobalLSTM", summary_str)
        self.assertIn("input", summary_str.lower())


class TestEasyToClassifyWakeSerialization(unittest.TestCase):
    def test_save_load_untrained(self):
        """Test saving and loading an untrained EasyToClassifyWakeClassifier."""
        config = EasyToClassifyWakeConfig(name="etc", num_classes=2)
        model = EasyToClassifyWakeClassifier(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            loaded = EasyToClassifyWakeClassifier.loadz(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())

    def test_save_load_with_model(self):
        """Test saving and loading EasyToClassifyWakeClassifier with built model."""
        config = EasyToClassifyWakeConfig(name="etc", num_classes=2, x_length=256, y_length=128)
        model = EasyToClassifyWakeClassifier(config=config)

        # Build model and run inference
        x = np.random.randn(2, 256, 31).astype(np.float32)
        original_output = model.infer(x)  # This builds the model

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            loaded = EasyToClassifyWakeClassifier.loadz(filepath)
            loaded_output = loaded.infer(x)

            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_model_summary_works(self):
        """Test that model.model.summary() works with shape information."""
        config = EasyToClassifyWakeConfig(name="etc", num_classes=2, x_length=256, y_length=128)
        model = EasyToClassifyWakeClassifier(config=config)

        # Build model via infer
        x = np.random.randn(2, 256, 31).astype(np.float32)
        model.infer(x)

        # Capture summary output
        summary_output = io.StringIO()
        model.model.summary(print_fn=lambda x: summary_output.write(x + "\n"))
        summary_str = summary_output.getvalue()

        # Verify summary contains layer information
        self.assertIn("EasyToClassifyWakeClassifier", summary_str)
        self.assertIn("input", summary_str.lower())


class TestArchiveFormat(unittest.TestCase):
    def test_archive_is_zip_explorable(self):
        """Test that .pisces files are standard zip archives."""
        config = TwoPathModelConfig(name="2path", num_classes=2)
        model = TwoPathSleepModel(config=config)

        # Build model first
        x = np.random.randn(2, 2048, 31, 1).astype(np.float32)
        _ = model.infer(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            # Should be a valid zip file
            self.assertTrue(zipfile.is_zipfile(filepath))

            # Should contain expected structure
            with zipfile.ZipFile(filepath, "r") as zf:
                names = zf.namelist()
                self.assertIn("metadata.json", names)
                # weights directory should have model.keras or model/ contents
                weights_files = [n for n in names if n.startswith("weights/")]
                self.assertGreater(len(weights_files), 0)

    def test_metadata_contains_version(self):
        """Test that metadata includes version information."""
        config = TwoPathModelConfig(name="2path", num_classes=2)
        model = TwoPathSleepModel(config=config)

        # Build model first
        x = np.random.randn(2, 2048, 31, 1).astype(np.float32)
        _ = model.infer(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.savez(filepath)

            with zipfile.ZipFile(filepath, "r") as zf:
                metadata = json.loads(zf.read("metadata.json"))
                self.assertIn("version", metadata)
                self.assertEqual(metadata["version"], "2.0")


if __name__ == "__main__":
    unittest.main()
