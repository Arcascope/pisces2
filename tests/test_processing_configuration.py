import unittest

import numpy as np

from pisces2.configuration.processing_configuration import ProcessingConfig


class TestProcessingConfigNormalization(unittest.TestCase):
    def test_fit_transform_znorm_axis1_ignores_dataset_stats(self):
        proc = ProcessingConfig(
            type="frequency_sum",
            normalization_mode="znorm_axis1",
            target_X_length=3,
        )

        recordings = [
            (
                np.array(
                    [
                        [1.0, 3.0],
                        [2.0, 6.0],
                        [4.0, 8.0],
                    ]
                ),
                "SURF",
            ),
            (
                np.array(
                    [
                        [10.0, 14.0],
                        [5.0, 9.0],
                    ]
                ),
                "SURF",
            ),
        ]

        transformed = proc.fit_transform(recordings)

        self.assertEqual(transformed.shape, (2, 3, 2))
        np.testing.assert_allclose(transformed[0].mean(axis=1), 0.0, atol=1e-6)
        np.testing.assert_allclose(transformed[1, :2].mean(axis=1), 0.0, atol=1e-6)
        self.assertEqual(proc.norm_stats, {})


if __name__ == "__main__":
    unittest.main()
