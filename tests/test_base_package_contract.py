import pytest

import frequensolve as fs

pytestmark = pytest.mark.unit


def test_base_install_executes_public_authoring_and_units_behavior():
    assert fs.__version__
    assert fs.Project.__name__ == "Project"
    assert str(1 * fs.ureg.meter) == "1 meter"


def test_quantity_payload_round_trip_and_contract_units():
    from frequensolve.units import contract_value, quantity_to_fs

    distances = fs.ureg.Quantity([0.25, 1.5], "km")
    payload = quantity_to_fs(distances)
    assert payload["value"] == [0.25, 1.5]
    assert contract_value(payload, "m") == [250, 1500]
    assert contract_value(payload, "km") == [0.25, 1.5]
    assert contract_value({"value": 5}, "m") == 5
    assert contract_value(5, "m") == 5
    with pytest.raises(ValueError, match="depth must have units compatible"):
        contract_value(payload, "s", "depth")
    with pytest.raises(ValueError, match="unexpected keys"):
        contract_value({**payload, "unit": "m"}, "km")
    with pytest.raises(TypeError, match="Expected Pint quantity"):
        quantity_to_fs(5)
