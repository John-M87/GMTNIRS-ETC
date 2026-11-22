"""Throughput-sheet handling (GMTNIRS_ETC.throughput)."""

import numpy as np
import pandas as pd
import pytest

from conftest import INSTRUMENTS
from GMTNIRS_ETC.file_handling import get_throughput_csv_path, load_instrument_config
from GMTNIRS_ETC.throughput import (
    format_throughput_data,
    get_throughput_per_band,
    load_throughput_data,
)


def test_format_uses_dot1_column_and_total_is_product():
    df = pd.DataFrame(
        {
            "Object": ["Mirror", "Detector"],
            "Composition": ["Al", "HgCdTe"],
            "J": [True, True],
            "J.1": [0.9, 0.5],
            "H": [0.8, 0.7],
        }
    )
    fmt = format_throughput_data(df, bands=["J", "H"])
    assert list(fmt.columns[:4]) == ["Object", "Composition", "J", "H"]
    np.testing.assert_allclose(fmt["J"], [0.9, 0.5])
    total = get_throughput_per_band(fmt, bands=["J", "H"])
    assert total.loc["total_band_throughput", "J"] == pytest.approx(0.45)
    assert total.loc["total_band_throughput", "H"] == pytest.approx(0.56)


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_instrument_sheets_give_physical_throughput(instrument):
    config = load_instrument_config(instrument)
    bands = list(config["bands_info"])
    fmt = format_throughput_data(load_throughput_data(get_throughput_csv_path(config)), bands=bands)
    total = get_throughput_per_band(fmt, bands=bands).loc["total_band_throughput"]
    assert np.all((total > 0) & (total <= 1)), total.to_dict()
