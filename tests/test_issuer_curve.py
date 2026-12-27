import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.issuer_curve import fit_curve, leave_one_out


def test_linear_recovery_and_edges():
    x = pd.Series([2., 1., 5., 4., 3.], index=list("abcde"))
    out = leave_one_out(x, 100 + 25*x)
    assert out.interior.tolist() == [True, False, False, True, True]
    assert out.n_peers.eq(4).all()
    assert out.slope.eq(25).all()
    np.testing.assert_allclose(out.linear, 100 + 25*x)
    np.testing.assert_allclose(out.local, (100 + 25*x).where(out.interior))
    assert out.at["e", "median"] == 175.


def test_target_quote_cannot_change_its_own_estimate():
    x = pd.Series([.7, 1.5, 1.85, 2.6, 3.7], index=list("abcde"))
    z = pd.Series([70., 111., 150., 210., 235.], index=x.index)
    before = leave_one_out(x, z)
    for i in x.index:
        changed = z.copy()
        changed[i] += 3000
        pd.testing.assert_series_equal(leave_one_out(x, changed).loc[i], before.loc[i])


def test_piecewise_interpolation_is_local_and_in_bp():
    p = fit_curve([4, 1, 2], [150, 240, 110]).predict(2.5)
    assert p["local"] == 120
    assert p["median"] == 150
    assert np.isnan(fit_curve([4, 1, 2], [150, 240, 110]).predict(4.1)["local"])


@pytest.mark.parametrize("x,z", [
    ([1, 2], [20, 40]), ([1, 2, 2], [1, 2, 3]), ([1, 2, 3], [1, 2]),
    ([1, 0, 2], [40, 30, 20]), ([1, 2, 3], [0, 1, np.nan]),
])
def test_bad_inputs(x, z):
    with pytest.raises(ValueError):
        fit_curve(x, z)


def test_issue_alignment():
    s = pd.Series([1, 2, 3, 4])
    with pytest.raises(ValueError):
        leave_one_out(s, s[::-1])
    with pytest.raises(ValueError):
        leave_one_out(s, s.set_axis([0, 1, 2, 2]))
