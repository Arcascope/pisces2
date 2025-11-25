
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pisces2.model_io as mio

GENERIC_BATCH = 65
GENERIC_X_SHAPE = (2048, 31)
GENERIC_Y_SHAPE = (1024,)
GENERIC_T_SHAPE = (2048,)
GENERIC_NAME_SHAPE = (GENERIC_BATCH,)

def get_zeros():
    return mio.ModelIOBundle(
        X=np.zeros(GENERIC_X_SHAPE),
        y=np.zeros(GENERIC_Y_SHAPE),
        time=np.arange(GENERIC_T_SHAPE[0]),
        subject_ids=np.full(GENERIC_NAME_SHAPE, ""),
        datasets=np.full(GENERIC_NAME_SHAPE, ""),
    )

def get_random(n_sets: int = 1,
               batch = GENERIC_BATCH,
               x_shape = GENERIC_X_SHAPE,
               y_shape = GENERIC_Y_SHAPE):
    rng = np.random.default_rng()
    x = rng.standard_normal((batch, *x_shape))
    y = rng.standard_normal((batch, *y_shape))
    t = np.arange(x_shape[0])
    sub_ids = np.full(batch, "SUBJECT_j")
    data_sets = np.full(batch, "DATA_i")
    n_per_set = GENERIC_BATCH // n_sets
    for i in range(n_sets):
        start_idx = i * n_per_set
        if i == n_sets - 1:  # last set gets remainder
            end_idx = GENERIC_BATCH
        else:
            end_idx = start_idx + n_per_set
        
        # Set dataset names
        data_sets[start_idx:end_idx] = f"DATA_{i}"
        
        # Set subject IDs
        for j, idx in enumerate(range(start_idx, end_idx)):
            sub_ids[idx] = f"SUBJECT_{j}"

    return mio.ModelIOBundle(
        X=x,
        y=y,
        time=t,
        subject_ids=sub_ids,
        datasets=data_sets,
    )



class TestModelIOAccess(unittest.TestCase):


    def test_unbatching_X_2d(self):
        b, t, f = (2, 5, 31)
        x = np.zeros((b, t, f))

        io = mio.ModelIOBundle(
            X=x, y=None, time=None, datasets=None, subject_ids=None)
        
        unbatched_x = io._unbatched_X()

        self.assertEqual(len(unbatched_x.shape), len(x.shape)-1)
        self.assertEqual(unbatched_x.shape[0], b * t)
        self.assertEqual(unbatched_x.shape[1], f)
    
    def test_unbatching_X_Nd(self):
        b, t, f = (2, 5, (7, 11, 13, 17, 19, 23))
        x = np.zeros((b, t, *f))

        io = mio.ModelIOBundle(
            X=x, y=None, time=None, datasets=None, subject_ids=None)
        
        unbatched_x = io._unbatched_X()

        self.assertEqual(len(unbatched_x.shape), len(x.shape)-1)
        self.assertEqual(unbatched_x.shape[0], b * t)
        for i in range(len(f)):
            self.assertEqual(unbatched_x.shape[1+i], f[i])
    
    def test_int_index(self):
        io = get_random()

        index = 2
        io_2 = io[index]

        self.assertEqual(io_2.X.ndim, io.X.ndim)
        self.assertEqual(io_2.y.ndim, io.y.ndim)
        self.assertEqual(io_2.time.ndim, io.time.ndim)
        self.assertEqual(io_2.datasets.ndim, io.datasets.ndim)
        self.assertEqual(io_2.subject_ids.ndim, io.subject_ids.ndim)

        # the .time array is the same for each io.X[i] so it should NOT change.
        # This is an "axis 0" index on the data
        self.assertTrue(np.all(np.equal(io_2.time, io.time)))
        self.assertTrue(np.all(np.equal(io_2.X, io.X[index])))
        self.assertTrue(np.all(np.equal(io_2.y, io.y[index])))
        self.assertTrue(np.all(np.equal(io_2.datasets, io.datasets[index])))
        self.assertTrue(np.all(np.equal(io_2.subject_ids, io.subject_ids[index])))

    def test_slice_index(self):
        io = get_random()

        index = slice(2, 10)
        io_2 = io[index]

        self.assertEqual(io_2.X.ndim, io.X.ndim)
        self.assertEqual(io_2.y.ndim, io.y.ndim)
        self.assertEqual(io_2.time.ndim, io.time.ndim)
        self.assertEqual(io_2.datasets.ndim, io.datasets.ndim)
        self.assertEqual(io_2.subject_ids.ndim, io.subject_ids.ndim)

        self.assertTrue(np.all(np.equal(io_2.time, io.time)))
        self.assertTrue(np.all(np.equal(io_2.X, io.X[index])))
        self.assertTrue(np.all(np.equal(io_2.y, io.y[index])))
        self.assertTrue(np.all(np.equal(io_2.datasets, io.datasets[index])))
        self.assertTrue(np.all(np.equal(io_2.subject_ids, io.subject_ids[index])))
    
    def test_boolean_index(self):
        io = get_random(n_sets=2)

        index = io.datasets == "DATA_0"
        io_2 = io[index]

        self.assertEqual(io_2.X.ndim, io.X.ndim)
        self.assertEqual(io_2.y.ndim, io.y.ndim)
        self.assertEqual(io_2.time.ndim, io.time.ndim)
        self.assertEqual(io_2.datasets.ndim, io.datasets.ndim)
        self.assertEqual(io_2.subject_ids.ndim, io.subject_ids.ndim)

        self.assertTrue(np.all(np.equal(io_2.time, io.time)))
        self.assertTrue(np.all(np.equal(io_2.X, io.X[index])))
        self.assertTrue(np.all(np.equal(io_2.y, io.y[index])))
        self.assertTrue(np.all(np.equal(io_2.datasets, io.datasets[index])))
        self.assertTrue(np.all(np.equal(io_2.subject_ids, io.subject_ids[index])))

class TestModelIOCombining(unittest.TestCase):
    def test_naive_combining(self):
        io_both = get_random(n_sets=2)
        
        io_0 = io_both[io_both.datasets == "DATA_0"]
        io_1 = io_both[io_both.datasets == "DATA_1"]

        io_recombined = mio.ModelIOBundle.combine([io_0, io_1])

        self.assertEqual(io_recombined.X.shape, io_both.X.shape)
        self.assertEqual(io_recombined.y.shape, io_both.y.shape)
        self.assertEqual(io_recombined.time.shape, io_both.time.shape)
        self.assertEqual(io_recombined.datasets.shape, io_both.datasets.shape)
        self.assertEqual(io_recombined.subject_ids.shape, io_both.subject_ids.shape)
    
    def test_mixed_combining(self):
        io_orig = get_random(n_sets=2)
        io_0 = io_orig[io_orig.datasets == "DATA_0"]
        io_1 = io_orig[io_orig.datasets == "DATA_1"]


        # move the mean of data set 0
        features_mean = 2 + np.mean(io_0.X[0], axis=0)
        io_0.X += features_mean
        # indices_to_shift = np.random.default_rng().integers(0, io_0.X.shape[1])
        # io_0.X[:, indices_to_shift, 0] = 100.0

        norm_level = 99.0
        io_recombined = mio.ModelIOBundle.combine_and_normalize(
            [io_0, io_1],
            feature_index=0,
            normalize_below=norm_level,
            target_X_length=io_orig.X.shape[1],
            target_y_length=io_orig.y.shape[1]
        )

        x_mean = io_recombined.X.mean(axis=1)
        batch_mean = x_mean.mean(axis=0)
        self.assertAlmostEqual(np.max(batch_mean), 0.0, places=1)
        # feature 0 should be almost the level


