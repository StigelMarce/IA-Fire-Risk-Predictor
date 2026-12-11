import pytest

from desktop_app import _fit_zoom


PROVINCE_BOUNDS = [[-28.162795, -56.055421], [-25.494315, -53.637383]]


def test_fit_zoom_adjusts_to_map_widget_size() -> None:
    assert _fit_zoom(PROVINCE_BOUNDS, 965, 820, min_zoom=2, max_zoom=19) == 8
    assert _fit_zoom(PROVINCE_BOUNDS, 500, 450, min_zoom=2, max_zoom=19) == 7


def test_fit_zoom_rejects_unavailable_widget_size() -> None:
    with pytest.raises(ValueError, match="tamaño"):
        _fit_zoom(PROVINCE_BOUNDS, 0, 820)
