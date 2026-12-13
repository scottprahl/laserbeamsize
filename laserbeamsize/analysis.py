"""
A module for finding the beam size in an monochrome image.

Full documentation is available at <https://laserbeamsize.readthedocs.io>

Simple and fast calculation of beam sizes from a single monochrome image based
on the ISO 11146 method of variances.  Some effort has been made to make
the algorithm automatically handle background noise.

Finding the center and diameters of a beam in a monochrome image is simple::

    >>> import imageio.v3 as iio
    >>> import laserbeamsize as lbs
    >>>
    >>> file = "https://raw.githubusercontent.com/scottprahl/laserbeamsize/main/docs/images/t-hene.pgm"
    >>> image = iio.imread(file)
    >>>
    >>> x, y, d_major, d_minor, phi = lbs.beam_size(image)
    >>> print("The center of the beam ellipse is at (%.0f, %.0f)" % (x, y))
    >>> print("The ellipse major diameter is %.0f pixels" % d_major)
    >>> print("The ellipse minor diameter is %.0f pixels" % d_minor)
    >>> print("The major axis of the ellipse is rotated %.0f° ccw from the horizontal" % (phi * 180/3.1416))
"""

import warnings

import numpy as np

from .background import subtract_iso_background, rotated_rect_mask
from .image_tools import rotate_image

__all__ = (
    "basic_beam_size",
    "beam_size",
)


def wrap_phi(phi: float) -> float:
    """Wrap phi to range (-π/2, π/2]."""
    phi = phi % np.pi  # map to [0, π)
    if phi > np.pi / 2:
        phi -= np.pi  # shift upper half to (-π/2, 0]
    return phi


def basic_beam_size(
    original: np.ndarray, phi_fixed: float | None = None
) -> tuple[float, float, float, float | None, float]:
    """
    Determine the beam center, diameters, and tilt using ISO 11146 standard.

    Find the center and sizes of an elliptical spot in an 2D array.
    The function does nothing to eliminate background noise.  It just finds the first
    and second order moments and returns the beam parameters. Consequently
    a beam spot in an image with a constant background will fail badly.

    FWIW, this implementation is roughly 800X faster than one that finds
    the moments using for loops.

    When background noise dominates, the moments are taken over the whole frame
    and the returned diameters are meaningless — they come out comparable to the
    image dimensions rather than to the beam.  Use `beam_size()` instead, which
    subtracts the background first.

    If every pixel is zero there is no centroid to find, so the image center is
    returned with both diameters and phi set to zero.

    phi_fixed defaults to None, in which case the best fitted angle for the
    ellipse is found.  If phi_fixed is specified, then an ellipse is rotated to
    that angle and fitted to the image.

    If the input is a masked array, masked pixels are treated as having zero
    weight in the moment calculations.

    Args:
        original: 2D array of image with beam spot (may be masked array)
        phi_fixed: angle that major axis of ellipse makes with horizontal [radians]

    Returns:
        xc: horizontal center of beam
        yc: vertical center of beam
        d_major: major axis (i.e, major diameter)
        d_minor: minor axis (i.e, minor diameter)
        phi: angle between major axis and horizontal [radians]
    """
    if np.ma.is_masked(original):  # convert masked values to zero
        image = np.ma.filled(original, 0).astype(float)
    else:
        image = original.astype(float)

    v, h = image.shape

    # total of all pixels
    p = np.sum(image, dtype=float)  # float avoids integer overflow

    # sometimes the image is all zeros, just return
    if p == 0:
        return int(h / 2), int(v / 2), 0, 0, 0

    # find the centroid
    hh = np.arange(h, dtype=float)  # float avoids integer overflow
    vv = np.arange(v, dtype=float)  # ditto
    xc = np.sum(np.dot(image, hh)) / p
    yc = np.sum(np.dot(image.T, vv)) / p

    # The rotated image is cropped at whole pixels, which can shift the beam by a
    # fraction of a pixel.  Use the shifted centroid for the variances, but return
    # the original one because the centroid does not depend on phi.
    xr, yr = xc, yc
    if phi_fixed is not None:
        image = rotate_image(image, xc, yc, -phi_fixed)
        p = np.sum(image, dtype=float)
        xr = np.sum(np.dot(image, hh)) / p
        yr = np.sum(np.dot(image.T, vv)) / p

    # find the variances
    hs = hh - xr
    vs = vv - yr
    xx = np.sum(np.dot(image, hs**2)) / p
    yy = np.sum(np.dot(image.T, vs**2)) / p

    xy = 0
    if phi_fixed is None:
        xy = np.dot(np.dot(image.T, vs), hs) / p

    diff = xx - yy
    disc = np.sqrt(diff**2 + 4 * xy**2)
    phi_ = 0.5 * np.arctan2(2 * xy, diff)

    d_major = np.sqrt(max(0, 8 * (xx + yy + disc)))

    if xx + yy - disc > 0:
        d_minor = np.sqrt(8 * (xx + yy - disc))
    else:
        d_minor = None

    if phi_fixed is None:
        phi_ *= -1  # negative because y=0 is at the top
        phi_ = wrap_phi(phi_)
    else:
        phi_ = phi_fixed

    return xc, yc, d_major, d_minor, phi_


def _validate_inputs(
    image: np.ndarray,
    mask_diameters: float = 3,
    corner_fraction: float = 0.035,
    nT: float = 3,
    max_iter: int = 25,
    phi_fixed: float | None = None,
) -> None:
    """
    Ensure arguments to validate inputs are sane.

    This is separate to keep the beam_size() a reasonable size.
    """
    if len(image.shape) > 2:
        raise ValueError("Color images not supported. Image must be 2D.")

    if mask_diameters <= 0 or mask_diameters > 5:
        raise ValueError("mask_diameters must be a positive number less than 5.")

    if corner_fraction < 0 or corner_fraction > 0.25:
        raise ValueError("corner_fraction must be a non-negative number less than 0.25.")

    if nT < 2 or nT > 4:
        raise ValueError("nT must be between 2 and 4.")

    if max_iter < 0 or not isinstance(max_iter, int):
        raise ValueError("max_iter must be a non-negative integer.")

    if phi_fixed is not None and abs(phi_fixed) > np.pi:
        raise ValueError("the angle phi should be in radians!")


def _refine_beam(
    image: np.ndarray,
    image_no_bkgnd: np.ndarray,
    beam: tuple[float, float, float, float | None, float],
    mask_diameters: float,
    max_iter: int,
    phi_fixed: float | None,
) -> tuple[tuple[float, float, float, float | None, float], bool]:
    """
    Repeat the moment calculation until two successive beams match.

    Args:
        image: 2D array of image of beam
        image_no_bkgnd: same image after background subtraction
        beam: initial guess for (xc, yc, d_major, d_minor, phi)
        mask_diameters: the size of the integration rectangle in diameters
        max_iter: maximum number of iterations, counting the initial guess
        phi_fixed: fixed tilt of ellipse in radians or None

    Returns:
        beam: refined (xc, yc, d_major, d_minor, phi)
        converged: False if max_iter was reached before two successive beams matched
    """
    for _iteration in range(1, max_iter):
        xc, yc, d_major, d_minor, phi = beam
        if d_minor is None:
            return beam, False

        # zero values outside the integration rectangle
        mask = rotated_rect_mask(image, xc, yc, mask_diameters * d_major, mask_diameters * d_minor, -phi)
        masked_image = np.copy(image_no_bkgnd)
        masked_image[~mask] = 0

        beam = basic_beam_size(masked_image, phi_fixed)
        if beam[3] is None:
            return beam, False

        if (
            abs(beam[0] - xc) < 1
            and abs(beam[1] - yc) < 1
            and abs(beam[2] - d_major) < 1
            and abs(beam[3] - d_minor) < 1
        ):
            return beam, True

    # with max_iter < 2 the initial guess is all that was asked for
    return beam, max_iter < 2


def beam_size(
    image: np.ndarray,
    mask_diameters: float = 3,
    corner_fraction: float = 0.035,
    nT: float = 3,
    max_iter: int = 25,
    phi_fixed: float | None = None,
    iso_noise: bool = True,
) -> tuple[float, float, float, float | None, float]:
    """
    Determine beam parameters in an image with noise.

    The function first estimates the elliptical spot by excluding all points
    that are less than the average value found in the corners of the image.

    These beam parameters are then used to determine a rectangle that surrounds
    the elliptical spot.  The rectangle size is `mask_diameters` times the spot
    diameters.  This is the integration region used for estimate a new beam
    spot.

    This process is repeated until two successive spot sizes match again as
    outlined in ISO 11146

    `corner_fraction` determines the size of the corners. ISO 11146-3
    recommends values from 2-5%.  The default value of 3.5% works pretty well.
    Setting `corner_fraction=0` disables the corner correction entirely so that
    no background is subtracted.  Only use it on images that are already
    background-free; otherwise the background dominates the second moments and
    the fit fails badly.

    `mask_diameters` is the size of the rectangular mask in diameters
    of the ellipse.  ISO 11146 states that `mask_diameters` should be 3.
    This default value works fine.

    `nT` accounts for noise in the background.  The background is estimated
    using the values in the corners of the image as `mean+nT * stdev`. ISO 11146
    states that `2<nT<4`.  The default value works fine.  When `iso_noise` is True,
    the initial estimate always uses `nT=4` so that noise does not swamp small beams.

    `max_iter` is the maximum number of iterations done before giving up.

    When `iso_noise` is True, an inaccurate background can make the minor diameter
    impossible to calculate or keep the iterations from settling. In either case a
    warning is issued and the values for `iso_noise=False` are returned instead.

    Args:
        image: 2D array of image of beam
        mask_diameters: (optional) the size of the integration rectangle in diameters
        corner_fraction: (optional) the fractional size of the corners
        nT: (optional) the multiple of background noise to remove
        max_iter: (optional) maximum number of iterations.
        phi_fixed: (optional) fixed tilt of ellipse in radians
        iso_noise: (optional) if True then allow negative pixel values

    Returns:
        xc: horizontal center of beam
        yc: vertical center of beam
        d_major: major axis (i.e, major diameter)
        d_minor: minor axis (i.e, minor diameter)
        phi: angle between major axis and horizontal axis [radians]
    """
    _validate_inputs(image, mask_diameters, corner_fraction, nT, max_iter, phi_fixed)

    # Zero background for initial guess at beam size.  Noise pixels that survive this
    # cut make the guess for a small beam far too large, so use the strictest cut that
    # ISO 11146-3 allows.  This is only for the guess when iso_noise is True.
    nT_guess = 4 if iso_noise else nT
    image_no_bkgnd = subtract_iso_background(image, corner_fraction=corner_fraction, nT=nT_guess, iso_noise=False)
    beam = basic_beam_size(image_no_bkgnd, phi_fixed)

    if iso_noise:  # follow iso background guidelines (positive & negative bkgnd values)
        image_no_bkgnd = subtract_iso_background(image, corner_fraction=corner_fraction, nT=nT, iso_noise=True)

    beam, converged = _refine_beam(image, image_no_bkgnd, beam, mask_diameters, max_iter, phi_fixed)

    if iso_noise and (beam[3] is None or not converged):
        problem = "found no minor diameter" if beam[3] is None else "did not converge"
        warnings.warn(
            f"beam_size() {problem} with iso_noise=True. The returned values are for iso_noise=False.",
            UserWarning,
            stacklevel=2,
        )
        return beam_size(image, mask_diameters, corner_fraction, nT, max_iter, phi_fixed, iso_noise=False)

    return beam
