"""Analytical wavelet and taper utilities for seismic source signals."""

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, List, Literal, Optional, Tuple, Union

import numpy as np

from frequensolve._optional import optional_dependency_error
from frequensolve.seismic.spectra import SampledWavelet, _readonly
from frequensolve.units import _magnitude_in
from frequensolve.util.fft import get_fft_backend

__all__ = [
    "WindowFunction",
    "BlackmanWindow",
    "GaussianWindow",
    "Wavelet",
    "RickerWavelet",
    "OrmsbyWavelet",
    "KlauderWavelet",
]


# ----------------------------------------------------------------------
# Window Functions
# ----------------------------------------------------------------------
class WindowFunction(ABC):
    """Abstract base class for window functions.

    This class defines the interface for window functions used in signal processing.
    """

    @abstractmethod
    def get(self, times: np.ndarray, n: int) -> np.ndarray:
        """Generate a window function of length n.

        Args:
            n (int): Number of points in the window.

        Returns:
            np.ndarray: Window array in [0,1].
        """
        pass


@dataclass
class GaussianWindow(WindowFunction):
    """Gaussian window function implementation.

    Attributes:
        sigma (float): The standard deviation of the Gaussian taper.
    """

    sigma: float

    def get(self, times: np.ndarray, n_dummy: int) -> np.ndarray:
        """Generate a normalized Gaussian taper of length n.

        Args:
            n (int): Number of points in the taper.

        Returns:
            np.ndarray: Taper array in [0,1].
        """
        from scipy.stats import norm

        n = len(times)
        vals = norm.pdf(np.linspace(0, 1, n), 0.5, self.sigma)
        mx = np.max(vals)
        vals = vals / mx
        return vals


@dataclass
class BlackmanWindow(WindowFunction):
    """Blackman window function implementation.

    Attributes:
        T (float): Duration of the window in seconds, or a time quantity.
    """

    T: float

    def __post_init__(self) -> None:
        self.T = _magnitude_in(self.T, "s", "T")

    def get(self, times, n: int) -> np.ndarray:
        """Generate a zero-phase Blackman taper matching the signal length.

        Returns:
            np.ndarray: Taper array in [0,1].
        """
        n = int(n)
        if n <= 0:
            return np.zeros(0)
        if self.T <= 0:
            return np.zeros(n)

        zero_phase = _zero_phase_times(times)
        if len(zero_phase) != n:
            zero_phase = _zero_phase_times(np.asarray(times)[:n])

        half_width = 0.5 * self.T
        vals = np.zeros(n)
        mask = np.abs(zero_phase) <= half_width
        if np.any(mask):
            u = (zero_phase[mask] + half_width) / self.T
            vals[mask] = 1.0 - (
                0.42 + 0.5 * np.cos(2 * np.pi * u) + 0.08 * np.cos(4 * np.pi * u)
            )
            peak = np.max(vals)
            if peak > 0:
                vals /= peak
        return vals

    def plot(self, times, **kwargs) -> None:
        """Plot the window function."""
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as exc:
            raise optional_dependency_error(
                "Window plotting",
                extra="visual",
                dependencies=("matplotlib",),
                error=exc,
            ) from exc
        plt.plot(times, self.get(times, len(times)), **kwargs)
        plt.show()


def _zero_phase_times(times: np.ndarray) -> np.ndarray:
    """Return FFT-ordered times with zero lag at index 0."""

    n = len(times)
    if n < 2:
        return np.zeros(n)
    dt = float(times[1] - times[0])
    indices = np.arange(n, dtype=float)
    indices[indices > n // 2] -= n
    return indices * dt


def _window_in_seconds(window: Any) -> Any:
    """Return a ``(kind, width)`` window with its width in seconds."""

    if isinstance(window, tuple) and len(window) == 2:
        return (window[0], _magnitude_in(window[1], "s", "window width"))
    return window


def _apply_taper(signal: np.ndarray, taper: Optional[Callable[[int], np.ndarray]]):
    if taper is None:
        return signal
    window = np.asarray(taper(len(signal)))
    if window.shape != signal.shape:
        raise ValueError("Wavelet taper returned an array with the wrong shape")
    return signal * window


def _normalize(signal: np.ndarray) -> np.ndarray:
    peak = float(np.nanmax(np.abs(signal))) if signal.size else 0.0
    return signal / peak if peak > 0 else signal


def _trapezoid_spectrum(
    frequencies: np.ndarray,
    corners: Union[List[float], Tuple[float, float, float, float]],
) -> np.ndarray:
    f1, f2, f3, f4 = [float(f) for f in corners]
    if not (0 <= f1 < f2 <= f3 < f4):
        raise ValueError("Ormsby frequencies must satisfy 0 <= f1 < f2 <= f3 < f4")

    amplitude = np.zeros_like(frequencies, dtype=float)
    if f2 > f1:
        mask = (frequencies >= f1) & (frequencies < f2)
        amplitude[mask] = (frequencies[mask] - f1) / (f2 - f1)
    mask = (frequencies >= f2) & (frequencies <= f3)
    amplitude[mask] = 1.0
    if f4 > f3:
        mask = (frequencies > f3) & (frequencies <= f4)
        amplitude[mask] = (f4 - frequencies[mask]) / (f4 - f3)
    return amplitude


# ----------------------------------------------------------------------
# Wavelet
# ----------------------------------------------------------------------
@dataclass(init=False)
class Wavelet:
    """Base analytical wavelet with cached time- and frequency-domain samples.

    Attributes:
        f: Wavelet frequency parameter or parameter list.
        window: Optional taper specification.
        center: Center time for zero-phase placement.
        causal: Whether generated samples are placed causally.
        scale: Amplitude multiplier applied to generated samples.
    """

    f: Union[float, List[float]]
    window: Optional[Tuple[Literal["gaussian", "blackman"], float]] = None
    f_max: float = field(init=False)
    _center: float = field(default=0.0, init=False, repr=False)
    _causal: bool = field(default=False, init=False, repr=False)
    _scale: float = field(default=1.0, init=False, repr=False)
    _times: Optional[np.ndarray] = field(default=None, init=False)
    _signal: Optional[np.ndarray] = field(default=None, init=False)
    _frequencies: Optional[np.ndarray] = field(default=None, init=False)
    _spectrum: Optional[np.ndarray] = field(default=None, init=False)

    def __init__(
        self,
        f: Union[float, List[float]],
        center: float = 0.0,
        window: Optional[Tuple[Literal["gaussian", "blackman"], float]] = None,
        causal: bool = False,
        scale: float = 1.0,
    ):
        """Create a wavelet definition.

        Subclasses provide the actual sample-generation formula through
        ``_generate`` and set ``f_max`` during post-initialization. Frequencies
        and times may be Pint quantities; bare numbers are hertz and seconds.
        """

        self.f = _magnitude_in(f, "Hz", "f")
        self._center = float(_magnitude_in(center, "s", "center"))
        self.window = _window_in_seconds(window)
        self._causal = bool(causal)
        self._scale = float(scale)
        self._times = None
        self._signal = None
        self._frequencies = None
        self._spectrum = None

    @property
    def center(self) -> float:
        """Wavelet center time. Use ``recenter`` to update cached samples."""

        return self._center

    @property
    def causal(self) -> bool:
        """Whether this wavelet is generated in causal form."""

        return self._causal

    @property
    def scale(self) -> float:
        """Amplitude scale applied during wavelet generation."""

        return self._scale

    @property
    def times(self) -> Optional[np.ndarray]:
        """Return the time samples used by the cached wavelet signal."""

        return self._times

    @times.setter
    def times(self, times: np.ndarray) -> None:
        """Set the time samples and invalidate cached properties.

        Args:
            times: The new time samples.
        """

        times = np.asarray(_magnitude_in(times, "s", "times"), dtype=float)
        if (
            times.ndim != 1
            or len(times) < 2
            or not np.all(np.isfinite(times))
            or times[1] <= times[0]
            or not np.allclose(
                np.diff(times), times[1] - times[0], rtol=1e-7, atol=1e-12
            )
        ):
            raise ValueError("Wavelet times must be finite, uniform and increasing")
        if self._times is not None and np.array_equal(times, self._times):
            return
        self._generate_for_times(times, invalidate_frequencies=True)

    def _generate(
        self, times: np.ndarray, taper: Optional[Callable[[int], np.ndarray]]
    ) -> None:
        """Generate samples on the requested grid in a concrete wavelet class."""
        raise NotImplementedError("Use a concrete analytical wavelet")

    def _generate_for_times(
        self, times: np.ndarray, *, invalidate_frequencies: bool
    ) -> None:
        self._times = _readonly(times, np.float64)
        self._spectrum = None
        if invalidate_frequencies:
            self._frequencies = None
        taper = Wavelet._get_window_callable(self._times, self.window)
        offset = (
            0
            if self._causal
            else np.searchsorted(self._times, self._center, side="left")
        )
        self._generate(self._times, taper)

        # if self.causal:
        #     self._signal = Wavelet._make_causal(self.signal)
        assert self._signal is not None
        self.signal = np.roll(self._signal, shift=offset)

    def recenter(self, center: float, times: Optional[np.ndarray] = None) -> np.ndarray:
        """Set the center time and regenerate cached time/frequency samples.

        Args:
            center: New center time in seconds.
            times: Optional replacement time samples.

        Returns:
            Regenerated time-domain signal.
        """

        self._center = float(_magnitude_in(center, "s", "center"))
        if times is not None:
            self._generate_for_times(np.asarray(times), invalidate_frequencies=True)
        elif self._times is not None:
            self._generate_for_times(self._times, invalidate_frequencies=False)
        else:
            self._evaluate_initial()
        assert self.signal is not None
        return self.signal

    @property
    def signal(self) -> Optional[np.ndarray]:
        """Return the cached time-domain wavelet signal."""

        return self._signal

    @signal.setter
    def signal(self, signal: np.ndarray) -> None:
        """Set the cached time-domain wavelet signal."""

        values = np.asarray(signal)
        if (
            values.ndim != 1
            or values.dtype.kind not in "fiu"
            or not np.all(np.isfinite(values))
        ):
            raise ValueError(
                "Wavelet signal must be a finite real one-dimensional array"
            )
        if self._times is None or len(values) != len(self._times):
            raise ValueError(
                "Signal length must match an explicit time grid; use SampledWavelet for recordings"
            )
        self._signal = _readonly(values, np.float64)
        self._spectrum = None
        self._frequencies = None

    @property
    def spectrum(self):
        """Compute the frequency-domain representation of the wavelet.

        Returns:
           np.ndarray: The frequency-domain representation of the wavelet.
        """
        if self._spectrum is None:
            self._evaluate_initial()
            fft = get_fft_backend()
            self._spectrum = _readonly(fft.rfft(self.signal), np.complex128)
        return self._spectrum

    @property
    def frequencies(self):
        """Compute the frequencies for the wavelet.

        Returns:
           np.ndarray: The frequencies for the wavelet.
        """
        if self._frequencies is None:
            self._evaluate_initial()
            assert self.signal is not None and self.times is not None
            n = len(self.signal)
            dt = self.times[1] - self.times[0]
            fft = get_fft_backend()
            self._frequencies = _readonly(fft.rfftfreq(n, d=dt), np.float64)
        return self._frequencies

    def evaluate(self, times: np.ndarray) -> np.ndarray:
        """Evaluate the wavelet at given times.

        Args:
            times: Time samples in seconds.

        Returns:
            Wavelet signal sampled at ``times``.
        """

        # Setting times will trigger re-evaluation if needed
        self.times = times
        assert self.signal is not None
        return self.signal

    def sample(
        self, times: np.ndarray, *, normalization: str = "dft"
    ) -> SampledWavelet:
        """Evaluate on an explicit grid without changing this definition or caches.

        Every supplied time is one sample, including the last. For an FFT grid
        with n samples, pass t0 + arange(n) * dt, not a repeated endpoint.
        """
        evaluated = copy.deepcopy(self)
        evaluated._times = None
        evaluated.times = times
        assert evaluated.times is not None
        # Generate zero-lag samples, then shift spectrally rather than rounding
        # the center to a sample index. The underlying analytical grid is periodic.
        taper = self._get_window_callable(evaluated.times, evaluated.window)
        evaluated._generate(evaluated.times, taper)
        dt = evaluated.times[1] - evaluated.times[0]
        signal = evaluated.signal
        assert signal is not None
        if not self.causal:
            phase = np.exp(
                -2j
                * np.pi
                * np.fft.rfftfreq(len(signal), dt)
                * (self.center - evaluated.times[0])
            )
            signal = np.fft.irfft(np.fft.rfft(signal) * phase, n=len(signal))
        return SampledWavelet(
            signal, dt=dt, t0=evaluated.times[0], normalization=normalization
        )

    def _evaluate_initial(self):
        if self.times is None:
            dt = 1.0 / (50.0 * self.f_max)
            T_max = 100.0 / self.f_max
            self.times = np.arange(0.0, T_max + dt, dt)

    @staticmethod
    def _get_window_callable(
        times: np.ndarray,
        window: Optional[
            Union[WindowFunction, Tuple[Literal["gaussian", "blackman"], float]]
        ] = None,
        sigma: Optional[float] = None,
    ) -> Optional[Callable[[int], np.ndarray]]:
        """Get a callable that returns a window of length n."""

        if isinstance(window, tuple):
            if window[0].lower() == "gaussian":
                window = GaussianWindow(sigma=window[1] / times[-1])
            elif window[0].lower() == "blackman":
                window = BlackmanWindow(T=window[1])
            else:
                raise ValueError(f"Unknown window type: {window[0]}")
        elif sigma is not None:  # legacy support
            window = GaussianWindow(sigma=sigma / times[-1])

        if window is not None:
            return lambda n: window.get(times, n)
        else:
            return None

    @staticmethod
    def _make_causal(signal: np.ndarray) -> np.ndarray:
        """Convert a wavelet to minimum phase (causal) form using Kolmogorov factorization.

        Args:
            signal: Input time-domain signal to make causal

        Returns:
            Causal (minimum phase) version of input signal
        """
        from scipy.signal import hilbert

        n = len(signal)
        fft = get_fft_backend()

        # Get spectrum and add small constant for stability
        spectrum = fft.rfft(signal)
        A = np.abs(spectrum)
        eps = np.max(A) * 1e-3
        Atmp = np.clip(A, eps, np.inf)

        # Compute minimum phase using Kolmogorov method
        lnA = np.log(Atmp)
        phi = np.imag(hilbert(lnA))
        phase_min = np.exp(-1j * phi)

        # Transform back to time domain
        signal_min = fft.irfft(phase_min * A, n=n)
        signal_min = signal_min[: len(signal_min) // 2 + 1]
        return signal_min

    def plot(self, ax_time=None, ax_freq=None, **kwargs):
        """Plot on a private display grid without modifying evaluation state."""
        return copy.deepcopy(self)._plot(ax_time=ax_time, ax_freq=ax_freq, **kwargs)

    def _plot(
        self, ax_time: Any = None, ax_freq: Any = None, **kwargs: Any
    ) -> Tuple[Any, Any]:
        """Plot the time-domain signal and frequency spectrum.

        Args:
            ax_time: Optional matplotlib axes for the time-domain signal.
            ax_freq: Optional matplotlib axes for the frequency spectrum.
            **kwargs: Plot styling plus wavelet display options such as
                ``T_max``, ``f_max``, ``figsize``, ``fontsize``, ``y_scale``,
                ``save_time``, and ``save_freq``.

        Returns:
            Tuple containing figures created for the time and frequency plots.
            An entry is ``None`` when the corresponding axes were supplied.
        """
        try:
            import matplotlib.pyplot as plt
        except ModuleNotFoundError as exc:
            raise optional_dependency_error(
                "Wavelet plotting",
                extra="visual",
                dependencies=("matplotlib",),
                error=exc,
            ) from exc

        self._evaluate_initial()

        assert self.times is not None and self.signal is not None
        f_max = _magnitude_in(kwargs.pop("f_max", self.f_max), "Hz", "f_max")

        # Axis limit kwargs
        Tf = _magnitude_in(kwargs.pop("T_max", 25.0 / f_max), "s", "T_max")
        if Tf > self.times[-1]:
            dt = self.times[1] - self.times[0]
            self.times = np.arange(0.0, Tf + dt, dt)
        nTf = np.searchsorted(self.times, Tf, side="left")
        nTf = np.minimum(nTf, len(self.times))

        nF = np.searchsorted(self.frequencies, f_max, side="left")
        nF = np.minimum(nF, len(self.frequencies))

        # Save kwargs
        save_time = kwargs.pop("save_time", None)
        save_freq = kwargs.pop("save_freq", None)
        dpi = kwargs.pop("dpi", None)
        y_scale = kwargs.pop("y_scale", None)

        # Formatting kwargs
        figsize = kwargs.pop("figsize", (6, 3))
        fontsize = kwargs.pop("fontsize", 10)
        plt.rcParams.update({"font.size": fontsize})

        fig_time = None
        if ax_time is None:
            fig_time, ax_time = plt.subplots(figsize=figsize)

        # Plot time-domain
        times = self.times
        signal = self.signal
        if signal.shape != times.shape:
            times = times[: signal.size]
        ax_time.plot(times[:nTf] - self.center, signal[:nTf], **kwargs)
        ax_time.set_xlabel("Time [s]")
        ax_time.set_ylabel("Amplitude")
        ax_time.grid(True, alpha=0.3)
        if save_time:
            ax_time.figure.savefig(
                save_time,
                bbox_inches="tight",
                **({"dpi": dpi} if dpi is not None else {}),
            )
            if fig_time is not None:
                plt.close(fig_time)
        elif fig_time is not None:
            plt.show()

        fig_freq = None
        if ax_freq is None:
            fig_freq, ax_freq = plt.subplots(figsize=figsize)

        # Plot frequency-domain
        if y_scale == "dB":
            normalized_spectrum = np.abs(self.spectrum) / np.max(np.abs(self.spectrum))
            ax_freq.plot(
                self.frequencies[:nF], 20 * np.log10(normalized_spectrum[:nF]), **kwargs
            )
            ax_freq.set_xlabel("Frequency [Hz]")
            ax_freq.set_ylabel("Amplitude [dB]")
            ax_freq.grid(True, alpha=0.3)
            ax_freq.set_yticks(np.arange(-80, 1, 20))
            ax_freq.set_yticks(np.arange(-80, 1, 10), minor=True)
            ax_freq.set_ylim(-80, 1)
        else:
            ax_freq.plot(self.frequencies[:nF], np.abs(self.spectrum[:nF]), **kwargs)
            ax_freq.set_xlabel("Frequency [Hz]")
            ax_freq.set_ylabel("Amplitude")
            ax_freq.grid(True, alpha=0.3)

        ax_freq.grid(True, which="minor", linestyle=":", alpha=0.3)
        if save_freq:
            ax_freq.figure.savefig(
                save_freq,
                bbox_inches="tight",
                **({"dpi": dpi} if dpi is not None else {}),
            )
            if fig_freq is not None:
                plt.close(fig_freq)
        elif fig_freq is not None:
            plt.show()

        return fig_time, fig_freq


class RickerWavelet(Wavelet):
    """Ricker wavelet.

    Attributes:
        f (float): Central frequency of the Ricker wavelet.
        center (float): Time shift used to place the wavelet peak in sampled
            traces. Defaults to the quiet onset of ``TimeFunction.ricker``,
            ``1.24 / f``.
        window (Optional[Union[WindowFunction,Tuple[Literal["gaussian", "blackman"], float]]]):
            Window function to apply to the wavelet.
        causal (bool): Whether to make the wavelet causal.
        times (Optional[np.ndarray]): Time points to sample the wavelet at. If None, the wavelet
            will be generated when needed.
    """

    def __init__(
        self,
        f: Union[float, List[float]],
        center: Optional[float] = None,
        window: Optional[
            Union[WindowFunction, Tuple[Literal["gaussian", "blackman"], float]]
        ] = None,
        causal: bool = False,
        scale: float = 1.0,
    ):
        """Create a Ricker wavelet.

        Args:
            f: Central frequency in hertz, or a frequency quantity. A one-item
                sequence is accepted for compatibility with analytical-signal
                frequency lists.
            center: Peak center time in seconds, or a time quantity. Defaults
                to ``1.24 / f``, the delay ``TimeFunction.ricker`` uses, so
                frequency-domain synthesis and transient traces line up.
            window: Optional taper specification.
            causal: Whether to generate causal placement.
            scale: Amplitude multiplier.
        """

        f = _magnitude_in(f, "Hz", "f")
        f0 = f[0] if isinstance(f, (list, tuple, np.ndarray)) else f
        f0 = float(f0)
        if f0 <= 0.0:
            raise ValueError("Ricker wavelet frequency must be positive")
        if center is None:
            from frequensolve.simulation.time import TimeFunction

            center = TimeFunction.ricker(f0).delay
        center = _magnitude_in(center, "s", "center")

        super().__init__(
            f=f0,
            center=float(center),
            window=window,
            causal=causal,
            scale=scale,
        )
        self.__post_init__()

    def __post_init__(self):
        """Set a conservative maximum display frequency for the wavelet."""

        self.f_max = 3 * self.f

    def _generate(
        self, times: np.ndarray, taper: Optional[Callable[[int], np.ndarray]]
    ) -> None:
        """Generate the wavelet signal."""

        tau = _zero_phase_times(times)
        arg = (np.pi * float(self.f) * tau) ** 2
        signal = (1.0 - 2.0 * arg) * np.exp(-arg)
        signal = _apply_taper(signal, taper)
        self.signal = _normalize(signal) * self.scale


@dataclass
class OrmsbyWavelet(Wavelet):
    """Band-limited Ormsby wavelet.

    Args:
        f: Four corner frequencies ``[f1, f2, f3, f4]`` in hertz, or a
            frequency quantity array.
        center: Center time in seconds, or a time quantity.
        window: Optional taper specification.
        causal: Whether to generate a causal signal.
        scale: Amplitude scale.
    """

    def __init__(
        self,
        f: Union[List[float], Tuple[float, float, float, float]],
        center: float = 0.0,
        window: Optional[
            Union[WindowFunction, Tuple[Literal["gaussian", "blackman"], float]]
        ] = None,
        causal: bool = False,
        scale: float = 1.0,
    ):
        """Create an Ormsby wavelet from ``[f1, f2, f3, f4]`` corners."""

        super().__init__(
            f=f,
            center=center,
            window=window,
            causal=causal,
            scale=scale,
        )
        self.__post_init__()

    def __post_init__(self):
        """Post-initialization hook."""
        if len(self.f) != 4:
            raise ValueError(
                "Ormsby wavelet requires four frequencies [f1, f2, f3, f4]."
            )
        self.f_max = 1.2 * self.f[-1]

    def _generate(
        self, times: np.ndarray, taper: Optional[Callable[[int], np.ndarray]]
    ) -> None:
        """Generate the wavelet signal."""

        if len(times) < 2:
            self.signal = np.zeros_like(times, dtype=float)
            return
        dt = float(times[1] - times[0])
        frequencies = np.fft.rfftfreq(len(times), d=dt)
        spectrum = _trapezoid_spectrum(frequencies, self.f)
        signal = np.fft.irfft(spectrum.astype(np.complex128), n=len(times))
        signal = _apply_taper(signal, taper)
        self.signal = _normalize(signal) * self.scale


@dataclass
class KlauderWavelet(Wavelet):
    """Klauder linear-sweep wavelet.

    Args:
        f: Sweep frequency range ``[f0, f1]`` in hertz, or a frequency
            quantity array.
        center: Center time in seconds, or a time quantity.
        window: Optional taper specification.
        causal: Whether to generate a causal signal.
        scale: Amplitude scale.
    """

    def __init__(
        self,
        f: Union[List[float], Tuple[float, float]],
        center: float = 0.0,
        window: Optional[
            Union[WindowFunction, Tuple[Literal["gaussian", "blackman"], float]]
        ] = None,
        causal: bool = False,
        scale: float = 1.0,
    ):
        """Create a Klauder wavelet from lower and upper sweep frequencies."""

        super().__init__(
            f=f,
            center=center,
            window=window,
            causal=causal,
            scale=scale,
        )
        self.__post_init__()

    def __post_init__(self):
        """Post-initialization hook."""
        if len(self.f) != 2:
            raise ValueError("Klauder wavelet requires two frequencies [f0, f1].")

        self.f_max = 1.2 * self.f[-1]

    def _generate(
        self, times: np.ndarray, taper: Optional[Callable[[int], np.ndarray]]
    ) -> None:
        """Generate the wavelet signal."""

        from scipy.signal import chirp, correlate

        if len(times) < 2:
            self.signal = np.zeros_like(times, dtype=float)
            return
        dt = float(times[1] - times[0])
        duration = max(float(times[-1] - times[0]), dt)
        t = np.arange(len(times), dtype=float) * dt
        sweep = chirp(
            t,
            f0=float(self.f[0]),
            t1=duration,
            f1=float(self.f[1]),
            method="linear",
        )
        sweep = _apply_taper(sweep, taper)
        signal = correlate(sweep, sweep, mode="same", method="auto")
        signal = np.roll(signal, -len(signal) // 2)
        self.signal = _normalize(signal) * self.scale
