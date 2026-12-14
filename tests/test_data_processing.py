import numpy as np
import pandas as pd

from pisces2.constants import PSG_COL, PSG_DT, TIMESTAMP_COL
from pisces2.data_sets.data_processing import align_trim, mask_data


def _accel(start: float, end: float, hz: float = 50.0) -> pd.DataFrame:
    t = np.arange(start, end, 1.0 / hz)
    return pd.DataFrame({TIMESTAMP_COL: t, "x": 0.0, "y": 0.0, "z": 1.0})


def _psg(n_epochs: int) -> pd.DataFrame:
    return pd.DataFrame(
        {TIMESTAMP_COL: np.arange(n_epochs) * float(PSG_DT), PSG_COL: 1}
    )


def test_mask_data_masks_by_position_after_align_trim():
    """PSG trimmed at the start keeps non-zero index labels; masks must still
    land on the low-coverage epoch and its +/-3 neighbours."""
    psg = _psg(40)
    # Accel starts at epoch 10, with a gap covering epoch 20.
    accel = pd.concat(
        [_accel(10 * PSG_DT, 20 * PSG_DT), _accel(21 * PSG_DT, 40 * PSG_DT)]
    )
    accel_t, psg_t = align_trim(accel, psg)
    assert psg_t.index[0] == 10  # labels no longer start at 0

    masked = mask_data(accel_t, psg_t)

    epoch_idx = (masked[TIMESTAMP_COL] // PSG_DT).astype(int).to_numpy()
    is_masked = (masked[PSG_COL] == -2).to_numpy()
    expected = np.isin(epoch_idx, np.arange(17, 24))
    # The final epoch (39) has no accel after trimming, so it and its
    # neighbours are masked too.
    expected |= epoch_idx >= 36
    np.testing.assert_array_equal(is_masked, expected)


def test_mask_data_zero_based_index_unchanged():
    psg = _psg(20)
    accel = pd.concat([_accel(0, 10 * PSG_DT), _accel(11 * PSG_DT, 20 * PSG_DT + 1)])
    masked = mask_data(accel, psg)
    expected = np.isin(np.arange(20), np.arange(7, 14))
    np.testing.assert_array_equal((masked[PSG_COL] == -2).to_numpy(), expected)
