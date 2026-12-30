"""Imaging and inversion authoring API built on the Sauce imaging contracts.

Layers, lowest first: the contract layer (:mod:`frequensolve.imaging.data`,
:mod:`frequensolve.imaging.misfit`, :mod:`frequensolve.imaging._artifacts`,
:mod:`frequensolve.imaging.jobs`), control spaces
(:mod:`frequensolve.imaging.controls`), the problem and its linearizations
(:mod:`frequensolve.imaging.problem`) with Jacobian and normal operators
(:mod:`frequensolve.imaging.operators`), regularization and preconditioners
(:mod:`frequensolve.imaging.regularization`), and the workflows
(:mod:`frequensolve.imaging.workflows`, :mod:`frequensolve.imaging.results`),
the model extension (:mod:`frequensolve.imaging.extension`) and coherent
focusing objectives (:mod:`frequensolve.imaging.focusing`).
Import it as ``from frequensolve import imaging as im``.
"""

from frequensolve._exports import unique_exports
from frequensolve.imaging._artifacts import *  # noqa: F403
from frequensolve.imaging._artifacts import __all__ as _artifacts_all
from frequensolve.imaging._native_mass import NativeMass as NativeMass
from frequensolve.imaging._native_regularization import (
    NativeRegularization as NativeRegularization,
)
from frequensolve.imaging.angle_gather import angle_gather as angle_gather
from frequensolve.imaging.angle_gather import (
    angle_gather_adjoint as angle_gather_adjoint,
)
from frequensolve.imaging.cip import CIPSelection as CIPSelection
from frequensolve.imaging.cip import pick_cips as pick_cips
from frequensolve.imaging.controls import *  # noqa: F403
from frequensolve.imaging.controls import __all__ as _controls_all
from frequensolve.imaging.curvature import *  # noqa: F403
from frequensolve.imaging.curvature import __all__ as _curvature_all
from frequensolve.imaging.data import *  # noqa: F403
from frequensolve.imaging.data import __all__ as _data_all
from frequensolve.imaging.energy import SourceEnergy as SourceEnergy
from frequensolve.imaging.extended_image import HalfShifts as HalfShifts
from frequensolve.imaging.extended_image import eiv as eiv
from frequensolve.imaging.extended_image import pressure_eiv as pressure_eiv
from frequensolve.imaging.extended_job import ExtendedImageJob as ExtendedImageJob
from frequensolve.imaging.extension import *  # noqa: F403
from frequensolve.imaging.extension import __all__ as _extension_all
from frequensolve.imaging.focusing import *  # noqa: F403
from frequensolve.imaging.focusing import __all__ as _focusing_all
from frequensolve.imaging.geology import CrossGradient as CrossGradient
from frequensolve.imaging.geology import Match as Match
from frequensolve.imaging.jobs import *  # noqa: F403
from frequensolve.imaging.jobs import __all__ as _jobs_all
from frequensolve.imaging.joint import JointProblem as JointProblem
from frequensolve.imaging.misfit import *  # noqa: F403
from frequensolve.imaging.misfit import __all__ as _misfit_all
from frequensolve.imaging.operators import *  # noqa: F403
from frequensolve.imaging.operators import __all__ as _operators_all
from frequensolve.imaging.problem import *  # noqa: F403
from frequensolve.imaging.problem import __all__ as _problem_all
from frequensolve.imaging.property_mesh import PropertyMesh as PropertyMesh
from frequensolve.imaging.receiver_blocks import ReceiverBlocks as ReceiverBlocks
from frequensolve.imaging.regularization import *  # noqa: F403
from frequensolve.imaging.regularization import __all__ as _regularization_all
from frequensolve.imaging.results import *  # noqa: F403
from frequensolve.imaging.results import __all__ as _results_all
from frequensolve.imaging.shot_profile import ShotProfileJob as ShotProfileJob
from frequensolve.imaging.spectral_attributes import ReceiverPool as ReceiverPool
from frequensolve.imaging.spectral_attributes import (
    SpectralAttribute as SpectralAttribute,
)
from frequensolve.imaging.spectral_attributes import (
    SpectralJetLinearization as SpectralJetLinearization,
)
from frequensolve.imaging.spectral_objective import (
    SpectralObjective as SpectralObjective,
)
from frequensolve.imaging.synthetic_array import SyntheticArray as SyntheticArray
from frequensolve.imaging.time_window import TimeWindow as TimeWindow
from frequensolve.imaging.tomography import ImageDomainProblem as ImageDomainProblem
from frequensolve.imaging.tomography import ImageObjective as ImageObjective
from frequensolve.imaging.transfer import Transfer as Transfer
from frequensolve.imaging.wasserstein import TraceWasserstein as TraceWasserstein
from frequensolve.imaging.windows import write_receiver_window as write_receiver_window
from frequensolve.imaging.workflows import *  # noqa: F403
from frequensolve.imaging.workflows import __all__ as _workflows_all

from frequensolve.imaging._transient_problem import (  # isort: skip
    TransientImagingProblem as TransientImagingProblem,
    TransientLinearization as TransientLinearization,
)

__all__ = unique_exports(
    [
        "CIPSelection",
        "JointProblem",
        "Match",
        "CrossGradient",
        "pick_cips",
        "PropertyMesh",
        "ReceiverBlocks",
        "Transfer",
        "NativeMass",
        "NativeRegularization",
        "SourceEnergy",
        "ExtendedImageJob",
        "ImageDomainProblem",
        "ImageObjective",
        "ShotProfileJob",
        "angle_gather",
        "angle_gather_adjoint",
        "HalfShifts",
        "eiv",
        "pressure_eiv",
        "ReceiverPool",
        "SyntheticArray",
        "SpectralAttribute",
        "SpectralJetLinearization",
        "SpectralObjective",
        "write_receiver_window",
        "TimeWindow",
        "TraceWasserstein",
        "TransientImagingProblem",
        "TransientLinearization",
    ],
    _controls_all,
    _curvature_all,
    _data_all,
    _misfit_all,
    _artifacts_all,
    _jobs_all,
    _problem_all,
    _operators_all,
    _regularization_all,
    _workflows_all,
    _results_all,
    _extension_all,
    _focusing_all,
)

from ._curvature_transfer import CurvatureTransfer
from .illumination import IlluminationCalibration, ReferenceIllumination
from .statistics import BFGSUncertainty, GaussianPrior, UncertaintyResult

__all__ += [
    "CurvatureTransfer",
    "BFGSUncertainty",
    "GaussianPrior",
    "UncertaintyResult",
    "ReferenceIllumination",
    "IlluminationCalibration",
]

from .awi import AWI, AWILinearization, AWIProblem
from .hv import HV, HVLinearization, HVProblem

__all__ += [
    "AWI",
    "AWIProblem",
    "AWILinearization",
    "HV",
    "HVProblem",
    "HVLinearization",
]

from .preconditioning import CoarseCorrection, ReceiverBlockDiagonal

__all__ += ["CoarseCorrection", "ReceiverBlockDiagonal"]

from .weighted_objective import WeightedObjective

__all__ += ["WeightedObjective"]

from .wri import WRIBalance, WRILinearization, WRIProblem, WRIReport

__all__ += ["WRIBalance", "WRILinearization", "WRIProblem", "WRIReport"]

from .time_lapse import DoubleDifference, SurveyVintage

__all__ += ["DoubleDifference", "SurveyVintage"]

from .identifiability import (
    CurvatureUpdate,
    MultiparameterSketch,
    TensorGridMetric,
    adaptive_preconditioner,
)

__all__ += [
    "CurvatureUpdate",
    "MultiparameterSketch",
    "TensorGridMetric",
    "adaptive_preconditioner",
]

from .wave_mesh import WaveMeshBand, WaveMeshEvaluation

__all__ += ["WaveMeshBand", "WaveMeshEvaluation"]
