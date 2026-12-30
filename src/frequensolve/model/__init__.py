"""Model and material-property APIs."""

from frequensolve._exports import unique_exports
from frequensolve.model.attenuation import *  # noqa: F403
from frequensolve.model.attenuation import __all__ as _attenuation_all
from frequensolve.model.blend import *  # noqa: F403
from frequensolve.model.blend import __all__ as _blend_all
from frequensolve.model.builder import ModelBuilder as ModelBuilder
from frequensolve.model.builder import Region as Region
from frequensolve.model.dispersion import *  # noqa: F403
from frequensolve.model.dispersion import __all__ as _dispersion_all
from frequensolve.model.earth import EarthModel as EarthModel
from frequensolve.model.implicit_geometry import *  # noqa: F403
from frequensolve.model.implicit_geometry import __all__ as _implicit_geometry_all
from frequensolve.model.layered import *  # noqa: F403
from frequensolve.model.layered import __all__ as _layered_all
from frequensolve.model.material_field import MaterialField as MaterialField
from frequensolve.model.model import *  # noqa: F403
from frequensolve.model.model import __all__ as _model_all
from frequensolve.model.parameterization import *  # noqa: F403
from frequensolve.model.parameterization import __all__ as _parameterization_all
from frequensolve.model.property import *  # noqa: F403
from frequensolve.model.property import __all__ as _property_all
from frequensolve.model.radial import *  # noqa: F403
from frequensolve.model.radial import __all__ as _radial_all
from frequensolve.model.regions import *  # noqa: F403
from frequensolve.model.regions import __all__ as _regions_all
from frequensolve.model.representation import *  # noqa: F403
from frequensolve.model.representation import __all__ as _representation_all
from frequensolve.model.stiffness import Orientation as Orientation
from frequensolve.model.stiffness import Stiffness as Stiffness
from frequensolve.model.topography import Topography as Topography

__all__ = unique_exports(
    _attenuation_all,
    _blend_all,
    (
        "MaterialField",
        "ModelBuilder",
        "Region",
        "EarthModel",
        "Topography",
        "Stiffness",
        "Orientation",
    ),
    _dispersion_all,
    _model_all,
    _layered_all,
    _implicit_geometry_all,
    _parameterization_all,
    _property_all,
    _regions_all,
    _representation_all,
    _radial_all,
)
