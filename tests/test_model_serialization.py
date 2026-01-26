"""Tests for CVModel serialization (.pisces archive format)."""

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
        config = TwoPathModelConfig(num_classes=2)
        model = TwoPathSleepModel(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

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
            loaded = TwoPathSleepModel.load(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())

    def test_save_load_trained(self):
        """Test saving and loading a built/trained TwoPathSleepModel."""
        config = TwoPathModelConfig(num_classes=2, x_length=2048, y_length=1024)
        model = TwoPathSleepModel(config=config)

        # Build the model with dummy data (batch, time, freq, channels)
        x = np.random.randn(2, 2048, 31, 1).astype(np.float32)
        original_output = model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = TwoPathSleepModel.load(filepath)
            loaded_output = loaded(x)

            # Outputs should match
            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_generic_load_dispatches(self):
        """Test that load_model correctly dispatches to TwoPathSleepModel."""
        config = TwoPathModelConfig(num_classes=2)
        model = TwoPathSleepModel(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = load_model(filepath)
            self.assertIsInstance(loaded, TwoPathSleepModel)


class TestLocalGlobalLSTMSerialization(unittest.TestCase):
    def test_save_load_untrained(self):
        """Test saving and loading an untrained LocalGlobalLSTM."""
        config = LocalGlobalLSTMConfig(num_classes=2)
        model = LocalGlobalLSTM(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = LocalGlobalLSTM.load(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())

    def test_save_load_trained(self):
        """Test saving and loading a built LocalGlobalLSTM."""
        config = LocalGlobalLSTMConfig(num_classes=2)
        model = LocalGlobalLSTM(config=config)

        # Build the model with dummy data
        x = np.random.randn(2, 2880, 1).astype(np.float32)
        original_output = model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = LocalGlobalLSTM.load(filepath)
            loaded_output = loaded(x)

            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_generic_load_dispatches(self):
        """Test that load_model correctly dispatches to LocalGlobalLSTM."""
        config = LocalGlobalLSTMConfig(num_classes=2)
        model = LocalGlobalLSTM(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = load_model(filepath)
            self.assertIsInstance(loaded, LocalGlobalLSTM)


class TestEasyToClassifyWakeSerialization(unittest.TestCase):
    def test_save_load_untrained(self):
        """Test saving and loading an untrained EasyToClassifyWakeClassifier."""
        config = EasyToClassifyWakeConfig(num_classes=2)
        model = EasyToClassifyWakeClassifier(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = EasyToClassifyWakeClassifier.load(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())

    def test_save_load_built(self):
        """Test saving and loading a built EasyToClassifyWakeClassifier."""
        config = EasyToClassifyWakeConfig(num_classes=2)
        model = EasyToClassifyWakeClassifier(config=config)

        # Build the model
        x = np.random.randn(2, 2880, 31).astype(np.float32)
        original_output = model(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = EasyToClassifyWakeClassifier.load(filepath)
            loaded_output = loaded(x)

            np.testing.assert_allclose(
                original_output.numpy(), loaded_output.numpy(), rtol=1e-5
            )

    def test_generic_load_dispatches(self):
        """Test that load_model correctly dispatches to EasyToClassifyWakeClassifier."""
        config = EasyToClassifyWakeConfig(num_classes=2)
        model = EasyToClassifyWakeClassifier(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = load_model(filepath)
            self.assertIsInstance(loaded, EasyToClassifyWakeClassifier)


class TestRandomForestSerialization(unittest.TestCase):
    def test_save_load_untrained(self):
        """Test saving and loading an untrained RandomForest."""
        config = RandomForestConfig(num_classes=2, num_trees=10)
        model = RandomForest(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            # Verify metadata
            with zipfile.ZipFile(filepath, "r") as zf:
                metadata = json.loads(zf.read("metadata.json"))
                self.assertEqual(metadata["model_class"], "RandomForest")
                self.assertEqual(metadata["backend"], "ydf")
                self.assertFalse(metadata["is_trained"])

            loaded = RandomForest.load(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())
            self.assertIsNone(loaded.forest)

    def test_save_load_trained(self):
        """Test saving and loading a trained RandomForest."""
        # Use explicit x_length and y_length that match input data shape
        config = RandomForestConfig(
            num_classes=2, num_trees=10, window=1, x_length=100, y_length=100
        )
        model = RandomForest(config=config)

        # Train with dummy data matching config dimensions
        x = np.random.randn(4, 100, 31).astype(np.float32)
        y = np.random.randint(0, 2, (4, 100))
        model.train_with_callbacks(
            train_x=x,
            train_y=y,
            val_x=None,
            val_y=None,
            initial_lr=0.001,
            weight_decay=0.0,
            epochs=1,
            batch_size=32,
            callbacks=[],
            checkpoint_path=None,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            # Verify metadata indicates trained
            with zipfile.ZipFile(filepath, "r") as zf:
                metadata = json.loads(zf.read("metadata.json"))
                self.assertTrue(metadata["is_trained"])

            loaded = RandomForest.load(filepath)
            self.assertIsNotNone(loaded.forest)

            # Verify inference works and produces same results
            original_output = model.infer(x)
            loaded_output = loaded.infer(x)
            np.testing.assert_allclose(original_output, loaded_output, rtol=1e-5)

    def test_generic_load_dispatches(self):
        """Test that load_model correctly dispatches to RandomForest."""
        config = RandomForestConfig(num_classes=2, num_trees=10)
        model = RandomForest(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = load_model(filepath)
            self.assertIsInstance(loaded, RandomForest)


class TestTimePCAClassifierSerialization(unittest.TestCase):
    def test_save_load_untrained(self):
        """Test saving and loading an untrained TimePCAClassifier."""
        config = TimePCAClassifierConfig(num_classes=2, num_modes=4)
        model = TimePCAClassifier(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            # Verify metadata
            with zipfile.ZipFile(filepath, "r") as zf:
                metadata = json.loads(zf.read("metadata.json"))
                self.assertEqual(metadata["model_class"], "TimePCAClassifier")
                self.assertEqual(metadata["backend"], "hybrid")
                self.assertFalse(metadata["is_trained"])

            loaded = TimePCAClassifier.load(filepath)
            self.assertEqual(loaded.config.to_dict(), config.to_dict())

    def test_generic_load_dispatches(self):
        """Test that load_model correctly dispatches to TimePCAClassifier."""
        config = TimePCAClassifierConfig(num_classes=2, num_modes=4)
        model = TimePCAClassifier(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            loaded = load_model(filepath)
            self.assertIsInstance(loaded, TimePCAClassifier)


class TestArchiveFormat(unittest.TestCase):
    def test_archive_is_zip_explorable(self):
        """Test that .pisces files are standard zip archives."""
        config = TwoPathModelConfig(num_classes=2)
        model = TwoPathSleepModel(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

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
        config = TwoPathModelConfig(num_classes=2)
        model = TwoPathSleepModel(config=config)

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "model.pisces"
            model.save(filepath)

            with zipfile.ZipFile(filepath, "r") as zf:
                metadata = json.loads(zf.read("metadata.json"))
                self.assertIn("version", metadata)
                self.assertEqual(metadata["version"], "1.0")


if __name__ == "__main__":
    unittest.main()
