import pytest
from src.safety_stock import suggest_safety_stock


def test_higher_target_needs_more_stock():
    units = [suggest_safety_stock(384, t) for t in (90, 95, 99)]
    assert units == sorted(set(units))


def test_busier_products_need_more_but_not_in_proportion():
    small, large = suggest_safety_stock(100, 95), suggest_safety_stock(400, 95)
    assert small < large < 4 * small


def test_result_is_a_whole_number_and_never_negative():
    for demand in (-5, 0, 0.4, 1000):
        units = suggest_safety_stock(demand, 95)
        assert isinstance(units, int) and units >= 0


def test_unknown_target_is_rejected():
    with pytest.raises(KeyError):
        suggest_safety_stock(100, 80)
