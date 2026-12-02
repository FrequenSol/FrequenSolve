# Copyright (c) 2023 - 2026 FrequenSol, LLC. All rights reserved.
# Proprietary and confidential. Unauthorized use, copying, modification,
# or distribution is prohibited except under a written license.

"""Temporal material export uses inline frames even with binary/HDF5 destinations."""
import numpy as np
import pytest
import xarray as xr

from frequensolve.model.model import ModelSubdomain
from frequensolve.model.property import Property
from frequensolve.util.mixins import ExportContext

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('dims', [('x', 'time'), ('time', 'x'), ('time',)])
@pytest.mark.parametrize('store', [None, object()])
def test_material_and_auxiliary_time_axes_stay_inline(tmp_path, dims, store):
    coords = {'time': ('time', [0., 1000.], {'units': 'ms'}),
              'x': ('x', [0., 1., 2.], {'units': 'm'})}
    shape = tuple(len(coords[d][1]) for d in dims)
    values = np.arange(np.prod(shape), dtype=float).reshape(shape) + 1500.
    array = xr.DataArray(values, dims=dims, coords={d: coords[d] for d in dims}, attrs={'units': 'm/s'})
    domain = ModelSubdomain(mesh_block_id=1, properties={'vp': array}, fields={'speed': array})
    payload = domain.to_fs(ExportContext(project_path=tmp_path, store=store))
    for field in (payload['properties']['vp'], payload['fields']['speed']):
        assert 'file' not in field
        assert field['dims'] == list(dims)
        assert field['coords']['time']['units'] == 'ms'
        assert field['data'] == values.ravel(order='F').tolist()
        xr.testing.assert_identical(Property.from_value(field).darr, array)
    assert not list(tmp_path.iterdir())


def test_single_time_sample_preserves_temporal_declaration():
    prop = Property(xr.DataArray([1500.], dims=['time'], coords={'time': [2.]}))
    assert prop.to_fs()['dims'] == ['time']
    assert prop.to_fs()['data'] == [1500.]


@pytest.mark.parametrize('times', [[1., 0.], [0., 0.], [0., np.nan]])
def test_invalid_time_coordinates_fail_export(times):
    prop = Property(xr.DataArray([1., 2.], dims=['time'], coords={'time': times}))
    with pytest.raises(ValueError, match='finite and strictly increasing'):
        prop.to_fs()
