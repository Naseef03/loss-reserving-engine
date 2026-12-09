from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# =============================================================================
# 1. IMPORTS — Swap names to match your engine/reserving_engine.py
# =============================================================================
from engine.reserving_engine import (
    cal_agetoage,       # returns triangle of individual r_{i,j} ratios
    cal_simpavg,                # accepts latest_n=[...], returns DataFrame indexed "Latest x"
    cal_volavg,                 # accepts latest_n=[...], returns DataFrame indexed "Latest x"
    cal_medavg,                 # accepts latest_n=[...], returns DataFrame indexed "Latest x"
    cal_geoavg,                 # accepts latest_n=[...] (remove if not built)
    build_ultimate_table,       # Sheet 3: (triangle, selected_series, tail_factor=1.0)
    build_unpaid_table,         # Sheet 4: (ult_reported, ult_paid)
    build_reported_pct_table,   # Cumulative Reported % table (1 / CDF)
)

# Column labels returned by your Sheet 3 & Sheet 4 tables (update to match yours)
COL_ULTIMATE = "Projected Ultimate Claims"
COL_CASE = "Case Outstanding (Current)"
COL_IBNR_REP = ("IBNR", "Reported")
COL_IBNR_PAID = ("IBNR", "Paid")
COL_UNPAID_REP = ("Unpaid claims Estimate", "Reported")
COL_UNPAID_PAID = ("Unpaid claims Estimate", "Paid")

EXPECTED_COLS = ["12 - 24", "24 - 36", "36 - 48", "48 - 60"]
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "benchmarks"


# =============================================================================
# 2. HELPERS & FIXTURES
# =============================================================================

def _assert_avg_table(actual, expected_rows, latest_n, expected_cols=EXPECTED_COLS):
    """Verify shape, '12 - 24' columns, 'Latest x' index labels, and values."""
    assert isinstance(actual, pd.DataFrame)

    expected_index = [f"Latest {n}" for n in latest_n]
    expected = pd.DataFrame(
        expected_rows, index=expected_index, columns=expected_cols, dtype=float
    )

    pd.testing.assert_frame_equal(
        actual.astype(float),
        expected,
        rtol=1e-6,
        check_dtype=False,
        check_names=False,
    )


@pytest.fixture
def tiny_reported_triangle():
    """5x5 cumulative reported triangle with exact, distinct Chapter 7 averages."""
    data = {
        12: [250.0, 250.0, 250.0, 500.0, 400.0],
        24: [500.0, 400.0, 350.0, 600.0, np.nan],
        36: [750.0, 500.0, 455.0, np.nan, np.nan],
        48: [900.0, 550.0, np.nan, np.nan, np.nan],
        60: [945.0, np.nan, np.nan, np.nan, np.nan],
    }
    return pd.DataFrame(data, index=[2021, 2022, 2023, 2024, 2025])


@pytest.fixture
def tiny_paid_triangle():
    """5x5 cumulative paid triangle paired with tiny_reported_triangle (Paid <= Reported)."""
    data = {
        12: [100.0, 100.0, 100.0, 150.0, 150.0],
        24: [300.0, 250.0, 220.0, 400.0, np.nan],
        36: [600.0, 400.0, 360.0, np.nan, np.nan],
        48: [850.0, 500.0, np.nan, np.nan, np.nan],
        60: [945.0, np.nan, np.nan, np.nan, np.nan],
    }
    return pd.DataFrame(data, index=[2021, 2022, 2023, 2024, 2025])


@pytest.fixture
def selected_reported_factors():
    """Fixed selected reported factors as a Series."""
    return pd.Series([1.50, 1.25, 1.20, 1.05], index=EXPECTED_COLS)


@pytest.fixture
def selected_paid_factors():
    """Fixed selected paid factors as a Series."""
    return pd.Series([2.50, 1.60, 1.25, 1.10], index=EXPECTED_COLS)


@pytest.fixture
def xyz_reported_triangle():
    """Friedland Ch. 7 XYZ Insurer reported benchmark triangle."""
    csv_path = DATA_DIR / "xyz_insurer_reported_ch7.csv"
    if not csv_path.exists():
        pytest.skip(f"Benchmark file not found at {csv_path}")
    return pd.read_csv(csv_path, index_col=0, skipinitialspace=True)


@pytest.fixture
def xyz_paid_triangle():
    """Friedland Ch. 7 XYZ Insurer paid benchmark triangle."""
    csv_path = DATA_DIR / "xyz_insurer_paid_ch7.csv"
    if not csv_path.exists():
        pytest.skip(f"Benchmark file not found at {csv_path}")
    return pd.read_csv(csv_path, index_col=0, skipinitialspace=True)


# =============================================================================
# A. LINK RATIOS & CHAPTER 7 AVERAGES (Unit Tests on tiny_reported_triangle)
# =============================================================================

def test_age_to_age_ratios_and_nan_mask(tiny_reported_triangle):
    actual = cal_agetoage(tiny_reported_triangle)

    # Note: If your function drops the final all-NaN row (2025),
    # change shape to (4, 4), remove the last row below, and change NaN count to 6.
    assert actual.shape == (5, 4)

    expected = pd.DataFrame(
        [
            [2.00, 1.50, 1.20, 1.05],
            [1.60, 1.25, 1.10, np.nan],
            [1.40, 1.30, np.nan, np.nan],
            [1.20, np.nan, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
        ],
        index=[2021, 2022, 2023, 2024, 2025],
        columns=EXPECTED_COLS,
    )

    pd.testing.assert_frame_equal(
        actual, expected, rtol=1e-6, check_dtype=False, check_names=False
    )
    assert actual.isna().sum().sum() == 10


def test_cal_simpavg_multiple_windows(tiny_reported_triangle):
    ratios = cal_agetoage(tiny_reported_triangle)
    latest_n = [4, 3, 2]

    actual = cal_simpavg(ratios, latest_n=latest_n)
    expected_rows = [
        [1.55, 1.35, 1.15, 1.05],   # Latest 4
        [1.40, 1.35, 1.15, 1.05],   # Latest 3
        [1.30, 1.275, 1.15, 1.05],  # Latest 2 (48 - 60 has 1 cell -> returns 1.05)
    ]
    _assert_avg_table(actual, expected_rows, latest_n=latest_n)


def test_cal_volavg_multiple_windows(tiny_reported_triangle):
    latest_n = [4, 3, 2]

    actual = cal_volavg(tiny_reported_triangle, latest_n=latest_n)
    expected_rows = [
        [1.48, 1.364, 1.16, 1.05],           # Latest 4
        [1.35, 1.364, 1.16, 1.05],           # Latest 3
        [950 / 750, 955 / 750, 1.16, 1.05],  # Latest 2 (48 - 60 has 1 cell -> returns 1.05)
    ]
    _assert_avg_table(actual, expected_rows, latest_n=latest_n)


def test_cal_medavg_multiple_windows_and_fallback(tiny_reported_triangle):
    ratios = cal_agetoage(tiny_reported_triangle)
    latest_n = [4, 3]

    actual = cal_medavg(ratios, latest_n=latest_n)
    # Columns "36 - 48" (2 cells) and "48 - 60" (1 cell) have < 3 ratios:
    # replace 1.15 / 1.05 with np.nan if your fallback returns NaN instead of simple mean
    expected_rows = [
        [1.50, 1.30, 1.15, 1.05],  # Latest 4: drop 2.00 & 1.20 -> mean(1.60, 1.40) = 1.50
        [1.40, 1.30, 1.15, 1.05],  # Latest 3: drop 1.60 & 1.20 -> 1.40
    ]
    _assert_avg_table(actual, expected_rows, latest_n=latest_n)


def test_cal_geoavg_multiple_windows(tiny_reported_triangle):
    ratios = cal_agetoage(tiny_reported_triangle)
    latest_n = [4, 3, 2]

    actual = cal_geoavg(ratios, latest_n=latest_n)
    expected_rows = [
        [
            (2.00 * 1.60 * 1.40 * 1.20) ** 0.25,
            (1.50 * 1.25 * 1.30) ** (1 / 3),
            (1.20 * 1.10) ** 0.5,
            1.05,
        ],
        [
            (1.60 * 1.40 * 1.20) ** (1 / 3),
            (1.50 * 1.25 * 1.30) ** (1 / 3),
            (1.20 * 1.10) ** 0.5,
            1.05,
        ],
        [
            (1.40 * 1.20) ** 0.5,
            (1.25 * 1.30) ** 0.5,
            (1.20 * 1.10) ** 0.5,
            1.05,
        ],
    ]
    _assert_avg_table(actual, expected_rows, latest_n=latest_n)


# =============================================================================
# B. PROJECTION TABLES (SHEET 3, SHEET 4 & CUMULATIVE REPORTED %)
# =============================================================================

def test_ultimate_and_unpaid_tables_exact(
    tiny_reported_triangle,
    tiny_paid_triangle,
    selected_reported_factors,
    selected_paid_factors,
):
    ult_rep = build_ultimate_table(
        tiny_reported_triangle, selected_reported_factors, tail_factor=1.0
    )
    ult_paid = build_ultimate_table(
        tiny_paid_triangle, selected_paid_factors, tail_factor=1.0
    )
    unpaid = build_unpaid_table(ult_rep, ult_paid)

    # 0. Verify Accident Year column stays intact (swap column name if yours differs)
    expected_years = pd.Series([2021, 2022, 2023, 2024, 2025])
    pd.testing.assert_series_equal(
        ult_rep["Accident Year"], expected_years, check_names=False, check_dtype=False
    )
    pd.testing.assert_series_equal(
        unpaid["Accident Year"], expected_years, check_names=False, check_dtype=False
    )

    # 1. Sheet 3 Ultimates (default 0..4 RangeIndex)
    pd.testing.assert_series_equal(
        ult_rep[COL_ULTIMATE],
        pd.Series([945.00, 577.50, 573.30, 945.00, 945.00]),
        check_names=False,
        rtol=1e-6,
    )
    pd.testing.assert_series_equal(
        ult_paid[COL_ULTIMATE],
        pd.Series([945.00, 550.00, 495.00, 880.00, 825.00]),
        check_names=False,
        rtol=1e-6,
    )

    # 2. Sheet 4 Breakdown (Case, IBNR, Total Unpaid)
    pd.testing.assert_series_equal(
        unpaid[COL_CASE],
        pd.Series([0.00, 50.00, 95.00, 200.00, 250.00]),
        check_names=False,
        rtol=1e-6,
    )
    pd.testing.assert_series_equal(
        unpaid[COL_IBNR_REP],
        pd.Series([0.00, 27.50, 118.30, 345.00, 545.00]),
        check_names=False,
        rtol=1e-6,
    )
    pd.testing.assert_series_equal(
        unpaid[COL_IBNR_PAID],
        pd.Series([0.00, 0.00, 40.00, 280.00, 425.00]),
        check_names=False,
        rtol=1e-6,
    )
    pd.testing.assert_series_equal(
        unpaid[COL_UNPAID_REP],
        pd.Series([0.00, 77.50, 213.30, 545.00, 795.00]),
        check_names=False,
        rtol=1e-6,
    )
    pd.testing.assert_series_equal(
        unpaid[COL_UNPAID_PAID],
        pd.Series([0.00, 50.00, 135.00, 480.00, 675.00]),
        check_names=False,
        rtol=1e-6,
    )

    # 3. Sheet 4 Accounting Identities across every row: Total Unpaid == Case + IBNR
    pd.testing.assert_series_equal(
        unpaid[COL_UNPAID_REP],
        unpaid[COL_CASE] + unpaid[COL_IBNR_REP],
        check_names=False,
        rtol=1e-9,
    )
    pd.testing.assert_series_equal(
        unpaid[COL_UNPAID_PAID],
        unpaid[COL_CASE] + unpaid[COL_IBNR_PAID],
        check_names=False,
        rtol=1e-9,
    )


def test_cumulative_reported_pct_matches_inverse_cdf(selected_reported_factors):
    pct_table = build_reported_pct_table(selected_reported_factors, tail_factor=1.0)

    # Expected 1 / CDF from age 12 -> 60 (reverse list if your table is ordered 60 -> 12)
    expected_pcts = [80 / 189, 40 / 63, 50 / 63, 20 / 21, 1.0]

    actual_values = np.asarray(pct_table, dtype=float).flatten()
    assert actual_values == pytest.approx(expected_pcts, rel=1e-4)


@pytest.mark.parametrize(
    "tail_factor, exp_rep_ult, exp_paid_ult, exp_rep_unpaid, exp_paid_unpaid",
    [
        (1.00, 3985.80, 3695.00, 1630.80, 1340.00),
        (1.10, 4384.38, 4064.50, 2029.38, 1709.50),
    ],
)
def test_tail_factor_scaling(
    tiny_reported_triangle,
    tiny_paid_triangle,
    selected_reported_factors,
    selected_paid_factors,
    tail_factor,
    exp_rep_ult,
    exp_paid_ult,
    exp_rep_unpaid,
    exp_paid_unpaid,
):
    ult_rep = build_ultimate_table(
        tiny_reported_triangle, selected_reported_factors, tail_factor=tail_factor
    )
    ult_paid = build_ultimate_table(
        tiny_paid_triangle, selected_paid_factors, tail_factor=tail_factor
    )
    unpaid = build_unpaid_table(ult_rep, ult_paid)

    assert ult_rep[COL_ULTIMATE].sum() == pytest.approx(exp_rep_ult, abs=1e-2)
    assert ult_paid[COL_ULTIMATE].sum() == pytest.approx(exp_paid_ult, abs=1e-2)
    assert unpaid[COL_UNPAID_REP].sum() == pytest.approx(exp_rep_unpaid, abs=1e-2)
    assert unpaid[COL_UNPAID_PAID].sum() == pytest.approx(exp_paid_unpaid, abs=1e-2)


# =============================================================================
# C. FRIEDLAND CH. 7 BENCHMARK & ACCOUNTING INVARIANTS (XYZ Insurer)
# =============================================================================

def test_xyz_insurer_reconciles_with_friedland_exhibits(
    xyz_reported_triangle, xyz_paid_triangle
):
    """
    Fill in Friedland's exact printed Selected Factors, Tail Factors, and
    Sheet 3 / Sheet 4 totals for XYZ Insurer (Reported & Paid exhibits).
    """
    cols = [
        f"{xyz_reported_triangle.columns[i]} - {xyz_reported_triangle.columns[i + 1]}"
        for i in range(xyz_reported_triangle.shape[1] - 1)
    ]

    # TODO: Replace placeholders with Friedland Ch. 7 XYZ Insurer exhibit values
    rep_selected = pd.Series([1.0] * len(cols), index=cols)
    paid_selected = pd.Series([1.0] * len(cols), index=cols)
    rep_tail = 1.000
    paid_tail = 1.000

    expected_rep_ult_total = None     # Sheet 3 Reported Ultimate total
    expected_paid_ult_total = None    # Sheet 3 Paid Ultimate total
    expected_rep_unpaid_total = None  # Sheet 4 Total Unpaid (Reported method)
    expected_paid_unpaid_total = None # Sheet 4 Total Unpaid (Paid method)

    ult_rep = build_ultimate_table(
        xyz_reported_triangle, rep_selected, tail_factor=rep_tail
    )
    ult_paid = build_ultimate_table(
        xyz_paid_triangle, paid_selected, tail_factor=paid_tail
    )
    unpaid = build_unpaid_table(ult_rep, ult_paid)

    # 1. Sheet 4 Accounting Identities on every accident year row
    pd.testing.assert_series_equal(
        unpaid[COL_UNPAID_REP],
        unpaid[COL_CASE] + unpaid[COL_IBNR_REP],
        check_names=False,
        rtol=1e-6,
    )
    pd.testing.assert_series_equal(
        unpaid[COL_UNPAID_PAID],
        unpaid[COL_CASE] + unpaid[COL_IBNR_PAID],
        check_names=False,
        rtol=1e-6,
    )

    # 2. Textbook totals reconciliation (active once you fill in the numbers above)
    if expected_rep_ult_total is not None:
        assert ult_rep[COL_ULTIMATE].sum() == pytest.approx(
            expected_rep_ult_total, rel=1e-3
        )
    if expected_paid_ult_total is not None:
        assert ult_paid[COL_ULTIMATE].sum() == pytest.approx(
            expected_paid_ult_total, rel=1e-3
        )
    if expected_rep_unpaid_total is not None:
        assert unpaid[COL_UNPAID_REP].sum() == pytest.approx(
            expected_rep_unpaid_total, rel=1e-3
        )
    if expected_paid_unpaid_total is not None:
        assert unpaid[COL_UNPAID_PAID].sum() == pytest.approx(
            expected_paid_unpaid_total, rel=1e-3
        )


# =============================================================================
# D. BOUNDARIES, RECTANGULAR SHAPES & INPUT GUARDRAILS
# =============================================================================

def test_fully_developed_boundary_conditions(
    tiny_reported_triangle, tiny_paid_triangle
):
    """When all factors & tail = 1.0: Reported IBNR = 0, Reported Unpaid = Case, Paid Unpaid = 0."""
    flat_factors = pd.Series([1.0, 1.0, 1.0, 1.0], index=EXPECTED_COLS)

    ult_rep = build_ultimate_table(
        tiny_reported_triangle, flat_factors, tail_factor=1.0
    )
    ult_paid = build_ultimate_table(
        tiny_paid_triangle, flat_factors, tail_factor=1.0
    )
    unpaid = build_unpaid_table(ult_rep, ult_paid)

    assert unpaid[COL_IBNR_REP].sum() == pytest.approx(0.0, abs=1e-9)
    assert unpaid[COL_UNPAID_PAID].sum() == pytest.approx(0.0, abs=1e-9)
    pd.testing.assert_series_equal(
        unpaid[COL_UNPAID_REP],
        unpaid[COL_CASE],
        check_names=False,
        rtol=1e-9,
    )


def test_rectangular_triangle_does_not_fail():
    """6 accident years x 4 development periods (short-tail non-square matrix)."""
    rect = pd.DataFrame(
        {
            12: [100.0, 110.0, 120.0, 130.0, 140.0, 150.0],
            24: [150.0, 165.0, 180.0, 195.0, 210.0, np.nan],
            36: [180.0, 198.0, 216.0, 234.0, np.nan, np.nan],
            48: [189.0, 207.9, 226.8, np.nan, np.nan, np.nan],
        },
        index=[2020, 2021, 2022, 2023, 2024, 2025],
    )
    rect_cols = ["12 - 24", "24 - 36", "36 - 48"]

    ratios = cal_agetoage(rect)
    vw = cal_volavg(rect, latest_n=[3, 2])

    assert list(ratios.columns) == rect_cols
    _assert_avg_table(
        vw,
        [[1.50, 1.20, 1.05], [1.50, 1.20, 1.05]],
        latest_n=[3, 2],
        expected_cols=rect_cols,
    )


def test_non_numeric_triangle_raises_value_error():
    bad_df = pd.DataFrame({12: ["100", "bad_entry"], 24: [150.0, np.nan]})

    with pytest.raises((ValueError, TypeError)):
        cal_agetoage(bad_df)