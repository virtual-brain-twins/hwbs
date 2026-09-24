from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from hwbs.errors import ConfigurationError, RateError
from hwbs.timegrid import as_multiple, as_time, base_tick, format_ms, grid_times, lcm


class TestAsTime:
    def test_float_is_read_as_the_decimal_it_looks_like(self):
        assert as_time(0.1, "dt") == Fraction(1, 10)
        assert as_time(0.3, "T") / as_time(0.1, "dt") == 3

    @pytest.mark.parametrize(
        "value",
        [Fraction(1, 10), Decimal("0.1"), np.float64(0.1), np.float32(0.1), "0.1"],
        ids=["Fraction", "Decimal", "float64", "float32", "str"],
    )
    def test_spellings(self, value):
        if isinstance(value, str):
            with pytest.raises(TypeError, match="number of ms"):
                as_time(value, "dt")  # type: ignore[arg-type]
        else:
            assert as_time(value, "dt") == Fraction(1, 10)

    def test_integers(self):
        assert as_time(20, "dt") == 20
        assert as_time(np.int64(20), "dt") == 20

    def test_rejects_bool(self):
        with pytest.raises(TypeError):
            as_time(True, "dt")

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), Decimal("NaN")])
    def test_rejects_non_finite(self, value):
        with pytest.raises(ConfigurationError, match="finite"):
            as_time(value, "dt")

    def test_sign(self):
        with pytest.raises(ConfigurationError, match="dt of subnetwork 'x' must be positive"):
            as_time(0.0, "dt of subnetwork 'x'")
        with pytest.raises(ConfigurationError, match="non-negative"):
            as_time(-1.0, "warmup", allow_zero=True)
        assert as_time(0, "warmup", allow_zero=True) == 0


class TestMultiples:
    def test_exact_grid_point(self):
        # A delay of 5.0 against a step of 0.1 lands on sample 50, not 49.9999.
        assert as_multiple(as_time(5.0, "d"), as_time(0.1, "dt"), "d", "dt") == 50

    def test_error_names_both_quantities(self):
        with pytest.raises(RateError, match=r"T = 10\.05 ms .* the superstep = 0\.1 ms"):
            as_multiple(as_time(10.05, "T"), as_time(0.1, "dt"), "T", "the superstep")

    def test_error_type_is_selectable(self):
        with pytest.raises(ConfigurationError) as info:
            as_multiple(Fraction(3), Fraction(2), "a", "b", error=ConfigurationError)
        assert type(info.value) is ConfigurationError

    def test_base_tick_is_the_smallest_step_not_the_gcd(self):
        dts = [as_time(0.3, "a"), as_time(0.7, "b")]
        assert base_tick(dts) == Fraction(3, 10)
        with pytest.raises(RateError):
            as_multiple(dts[1], base_tick(dts), "b", "base")

    def test_lcm(self):
        assert lcm([1]) == 1
        assert lcm([1, 4, 6]) == 12
        assert lcm([1, 7, 11, 13]) == 1001


class TestLabels:
    def test_grid_times_are_the_nearest_floats(self):
        t = grid_times(3, Fraction(1, 10))
        assert t.dtype == np.float64
        assert t.tolist() == [0.1, 0.2, 0.3]  # 3 * 0.1 would be 0.30000000000000004

    def test_grid_times_long_run(self):
        step = Fraction(1, 10)
        t = grid_times(1_000_000, step)
        for k in [0, 1, 2, 12_345, 999_999]:
            assert t[k] == float((k + 1) * step)

    def test_grid_times_offset(self):
        t = grid_times(4, Fraction(1, 2), Fraction(1, 4))
        assert t.tolist() == [0.25, 0.75, 1.25, 1.75]

    def test_format_ms(self):
        assert format_ms(Fraction(1, 10)) == "0.1 ms"
        assert format_ms(Fraction(20)) == "20.0 ms"
        assert format_ms(Fraction(1, 3)) == "1/3 ms"
