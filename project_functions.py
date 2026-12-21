# Reese Laushot
# reusable functions for the galaxy project

import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import correlate, correlation_lags
from scipy.optimize import curve_fit


def splinterp(xnew, xold, yold):
    """Interpolate sampled values using a cubic spline.

    Parameters
    ----------
    xnew : array-like
        Positions where interpolated values are wanted.
    xold : array-like
        Original positions in strictly increasing order.
    yold : array-like
        Values at the original positions.

    Returns
    -------
    array
        Interpolated values, with NaN outside the original range.
    """
    spline = CubicSpline(xold, yold, extrapolate=False)
    return spline(xnew)


def correlation_peak(x, height, center, width, background):
    """Return a Gaussian peak with a constant background."""
    return background + height * np.exp(
        -0.5 * ((x - center) / width)**2
    )


def crosscorr(spectrum, reference, oversample=10, maxlag=10):
    """Measure a spectrum's displacement relative to a reference.

    Parameters
    ----------
    spectrum, reference : 1D arrays
        Finite spectra sampled on the same unit-spaced pixel grid.
    oversample : int
        Number of interpolated intervals per original pixel, at least 10.
    maxlag : float
        Largest allowed displacement in original pixels.

    Returns
    -------
    shift : float
        Positive means the spectrum is right of the reference.
        Apply -shift to align it with the reference.
    goodfit : bool
        Whether the Gaussian peak fit passed the checks.
    lags, correlation : arrays
        Tested displacements and normalized correlation values.
    """
    spectrum = np.asarray(spectrum, dtype=float)
    reference = np.asarray(reference, dtype=float)

    if (
        spectrum.ndim != 1
        or spectrum.shape != reference.shape
        or spectrum.size < 8
    ):
        raise ValueError("Use matching 1D spectra with at least 8 pixels")

    if not (
        np.all(np.isfinite(spectrum))
        and np.all(np.isfinite(reference))
    ):
        raise ValueError("Spectra must contain only finite values")

    if int(oversample) != oversample or oversample < 10:
        raise ValueError("oversample must be an integer of at least 10")

    if not 0 < maxlag < spectrum.size - 1:
        raise ValueError("maxlag must be positive and shorter than the spectrum")

    oversample = int(oversample)
    pixels = np.arange(spectrum.size, dtype=float)
    fine_pixels = np.linspace(
        0,
        spectrum.size - 1,
        (spectrum.size - 1) * oversample + 1
    )

    # interpolate each spectrum once and remove its mean
    first = splinterp(fine_pixels, pixels, spectrum)
    second = splinterp(fine_pixels, pixels, reference)
    first -= np.mean(first)
    second -= np.mean(second)

    scale = np.linalg.norm(first) * np.linalg.norm(second)

    if scale == 0:
        raise ValueError("A constant spectrum has no measurable shift")

    # pad both ends to prevent wrapping
    padding = first.size
    first = np.pad(first, (padding, padding))
    second = np.pad(second, (padding, padding))

    correlation = correlate(
        first, second, mode="full", method="fft"
    ) / scale

    lags = correlation_lags(
        first.size, second.size, mode="full"
    ) / oversample

    keep = np.abs(lags) <= maxlag
    lags = lags[keep]
    correlation = correlation[keep]

    peak = np.argmax(correlation)
    shift = float(lags[peak])
    goodfit = False

    if peak == 0 or peak == len(lags) - 1:
        warnings.warn("Correlation peak is at the search limit")
        return shift, goodfit, lags, correlation

    # try a smaller window if the first fit is poor
    for radius in (1.5, 0.6):
        nearby = np.abs(lags - lags[peak]) <= radius
        fit_x = lags[nearby]
        fit_y = correlation[nearby]

        if fit_x.size < 7:
            continue

        height = np.ptp(fit_y)

        if height <= 0:
            continue

        guess = [
            height,
            lags[peak],
            radius,
            np.min(fit_y)
        ]

        try:
            parameters, covariance = curve_fit(
                correlation_peak,
                fit_x,
                fit_y,
                p0=guess,
                bounds=(
                    [0, fit_x[0], 0.05, -np.inf],
                    [np.inf, fit_x[-1], 20, np.inf]
                ),
                maxfev=10000
            )

            fitted = correlation_peak(fit_x, *parameters)
            residual = np.sqrt(np.mean((fit_y - fitted)**2))

            goodfit = bool(
                np.all(np.isfinite(parameters))
                and np.all(np.isfinite(covariance))
                and abs(parameters[1] - lags[peak]) <= 2 / oversample
                and 0.051 < parameters[2] < 19.9
                and residual < 0.05 * height
            )

            if goodfit:
                shift = float(parameters[1])
                break

        except (RuntimeError, ValueError):
            continue

    if not goodfit:
        warnings.warn("Peak fit failed; using the sampled correlation peak")

    return shift, goodfit, lags, correlation