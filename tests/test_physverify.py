"""
Check the numerical code against references written from the physics.

No reference here is taken from the package.  Each one is derived from:

* [ISO1] ISO 11146-1:2005, cited by equation number.
* [ISO3] ISO/TR 11146-3:2004, cited by equation number.
* [SIEG] Siegman, "Lasers" (1986): the complex beam parameter q, the ABCD law
  q' = (Aq + B)/(Cq + D), and Hermite-Gauss modes, for which M2 = 2m + 1.

The module is skipped unless physverify is installed.  It is in the uv `dev`
dependency group, so `make test` runs these tests, but CI leaves it out.
"""

import math

import numpy as np
import pytest

import laserbeamsize as lbs

physverify = pytest.importorskip("physverify")
identities = pytest.importorskip("physverify.identities")

WAVELENGTH = 632.8e-9  # [m]

# sample positions in Rayleigh lengths, half inside 1 zR and half beyond 2 zR [ISO1 clause 9]
ISO_POSITIONS = np.array([-3, -2.7, -2.4, -2.1, -0.9, -0.6, -0.2, 0.1, 0.4, 0.8, 2.2, 2.5, 2.8, 3.1])


def _assert_identity(cases, **tolerances):
    """Assert that every (label, computed, reference) case agrees."""
    result = identities.check_identity(cases, **tolerances)
    assert result.status == "PASS", str(result)


def _principal_coordinates(h, v, xc, yc, phi):
    """Return pixel coordinates along the beam axes; phi is ccw on screen, where y points down."""
    x, y = np.meshgrid(np.arange(h, dtype=float), np.arange(v, dtype=float))
    right, up = x - xc, -(y - yc)
    return right * np.cos(phi) + up * np.sin(phi), -right * np.sin(phi) + up * np.cos(phi)


def _gaussian(h, v, xc, yc, d_major, d_minor, phi):
    """Return an elliptical Gaussian, E = exp(-2 a^2/wa^2 - 2 b^2/wb^2) with w = d/2."""
    a, b = _principal_coordinates(h, v, xc, yc, phi)
    return 1000 * np.exp(-8 * (a / d_major) ** 2 - 8 * (b / d_minor) ** 2)


def _hermite_gauss(m, w, size, xc, yc, phi):
    """Return the irradiance of the HG_m0 mode having Gaussian radius w [SIEG]."""
    a, b = _principal_coordinates(size, size, xc, yc, phi)
    hermite = np.polynomial.hermite.hermval(np.sqrt(2) * a / w, [0] * m + [1])
    return hermite**2 * np.exp(-2 * (a**2 + b**2) / w**2)


def _through_lens(distance, zR, f):
    """Return (waist distance after the lens, new Rayleigh length) from the ABCD law [SIEG]."""
    q_after = 1 / (1 / (distance + 1j * zR) - 1 / f)
    return -q_after.real, q_after.imag


def _hyperbola(w0, M2):
    """Return exact (z, d, zR) for a waist at z=0, using zR = pi w0^2 / (M2 lambda)."""
    zR = np.pi * w0**2 / WAVELENGTH / M2
    return ISO_POSITIONS * zR, 2 * w0 * np.sqrt(1 + ISO_POSITIONS**2), zR


# ---------------------------------------------------------------- image moments


@pytest.mark.parametrize("phi", [-1.2, -0.5, 0.2, 0.5, 1.2])
@pytest.mark.parametrize("d_major, d_minor", [(80, 40), (12, 8)])
def test_moments_recover_elliptical_gaussian(d_major, d_minor, phi):
    """[ISO1 eqs 1-5, 15, 18-20]: for a Gaussian, 4 sigma is the 1/e^2 diameter."""
    image = _gaussian(400, 300, 190.3, 140.7, d_major, d_minor, phi)
    truth = np.array([190.3, 140.7, d_major, d_minor, phi])
    _assert_identity(
        [
            ("basic_beam_size", np.array(lbs.basic_beam_size(image)), truth),
            ("beam_size", np.array(lbs.beam_size(image)), truth),
            ("beam_size with constant background", np.array(lbs.beam_size(image + 50)), truth),
        ],
        rtol=1e-6,
    )


def test_moments_converge_at_second_order_in_pixel_size():
    """
    Averaging a beam over pixels of side h adds h^2/12 to its variance.

    This is Sheppard's correction: the variance of a uniform pixel.  With d = 4 sigma
    the measured d^2 is high by 16 h^2/12, an error of order 2 in h.
    """
    d, width = 8.0, 24.0
    sizes = np.array([2, 1, 0.5, 0.25])
    excess = []
    for h in sizes:
        edges = np.linspace(-width, width, int(2 * width / h) + 1)
        profile = np.diff([math.erf(edge / (d / 4) / math.sqrt(2)) for edge in edges])  # exact pixel integrals
        d_major = lbs.basic_beam_size(np.outer(profile, profile))[2] * h
        excess.append(d_major**2 - d**2)
    result = physverify.check_order(sizes, excess, expected=2, tol=0.05)
    assert result.status == "PASS", str(result)
    _assert_identity([("16 h^2/12", np.array(excess), 16 * sizes**2 / 12)], rtol=1e-6)


@pytest.mark.parametrize("offset", [0, 0.4, np.pi / 4])
def test_fixed_angle_diameters_are_projected_variances(offset):
    """
    The variance along an axis at angle t to the major axis is s1^2 cos^2 t + s2^2 sin^2 t.

    The 0.1 pixel tolerance allows for the blur of the bilinear interpolation.
    """
    phi = 0.3
    image = _gaussian(400, 300, 190.3, 140.7, 80, 40, phi)
    _, _, d1, d2, _ = lbs.beam_size(image, phi_fixed=phi + offset)
    expected = [np.hypot(80 * np.cos(offset), 40 * np.sin(offset)), np.hypot(80 * np.sin(offset), 40 * np.cos(offset))]
    _assert_identity([("diameters", np.array([d1, d2]), np.array(expected))], atol=0.1, rtol=0)


@pytest.mark.parametrize("phi", [-0.5, 0.2, 0.5])
def test_fixed_angle_does_not_move_centroid(phi):
    """[ISO1 eqs 1-2]: the first moments do not depend on the orientation of the axes."""
    xc, yc = lbs.basic_beam_size(_gaussian(400, 300, 190.3, 140.7, 80, 40, phi), phi_fixed=phi)[:2]
    assert np.hypot(xc - 190.3, yc - 140.7) < 0.05


@pytest.mark.parametrize("phi", [-1.25, -0.5, 0.25, 1.0])
def test_rotation_conserves_power(phi):
    """Rotating an image that stays inside the frame keeps the integral of E."""
    image = _gaussian(400, 300, 190.3, 140.7, 40, 40, 0)
    rotated = lbs.rotate_image(image, 190.3, 140.7, phi)
    _assert_identity([("power", rotated.sum(), image.sum())], rtol=1e-5)


def test_noiseless_background_is_unilluminated():
    """[ISO3 eq 59]: only pixels with E > offset + nT * sigma are illuminated, here sigma = 0."""
    image = np.full((200, 200), 10.0)
    image[90:110, 90:110] = 100
    assert np.array_equal(lbs.iso_background_mask(image), image == 10)


# ------------------------------------------------------------ beam propagation


@pytest.mark.parametrize("M2", [1, 1.7])
def test_propagation_matches_complex_beam_parameter(M2):
    """[SIEG]: 1/q = 1/R - i lambda M2 / (pi w^2) with q = (z - z0) + i zR."""
    w0, z0 = 100e-6, 0.02
    zR = np.pi * w0**2 / (M2 * WAVELENGTH)
    cases: list[tuple] = [("Rayleigh length", lbs.z_rayleigh(w0, WAVELENGTH, M2), zR)]
    for z in (-0.1, 0.03, 0.4):
        inverse_q = 1 / (z - z0 + 1j * zR)
        radius = np.sqrt(-WAVELENGTH * M2 / np.pi / inverse_q.imag)
        cases.append(("beam radius", lbs.beam_radius(w0, WAVELENGTH, z, z0, M2), radius))
        cases.append(("wavefront curvature", lbs.curvature(w0, WAVELENGTH, z, z0, M2), 1 / inverse_q.real))
    _assert_identity(cases, rtol=1e-12)


def test_gouy_phase_matches_diffraction_integral():
    """
    The paraxial angular spectrum gives the on-axis phase directly [SIEG].

    With the exp(+ikz - i omega t) convention, u(0, z) exp(-ikz) is the integral of
    exp(-w0^2 K^2/4 - i K^2 z/(2k)) K dK.  The opposite convention flips the sign.
    """
    w0, k = 100e-6, 2 * np.pi / WAVELENGTH
    s = np.linspace(0, 60, 400_001)  # s = w0^2 K^2 / 4
    cases = []
    for z in (-0.1, 0.02, 0.1):
        field = np.trapezoid(np.exp(-s * (1 + 2j * z / (k * w0**2))), s)
        cases.append(("Gouy phase", lbs.gouy_phase(w0, WAVELENGTH, z), np.angle(field)))
    _assert_identity(cases, rtol=1e-6)


def test_divergence_is_far_field_limit():
    """
    [ISO1 eqs 8, 11, 14]: Theta = lim d(z)/z, M2 = pi d0 Theta/(4 lambda), d_f = f Theta.

    Expanding the hyperbola, d(z)/z - Theta falls as 1/z^2: order 2 in h = zR/z.
    """
    w0, M2, f = 100e-6, 1.7, 0.1
    theta = 4 * WAVELENGTH * M2 / np.pi / (2 * w0)
    zR = 2 * w0 / theta
    h = np.array([1 / 10, 1 / 20, 1 / 40, 1 / 80])
    errors = 2 * np.array([lbs.beam_radius(w0, WAVELENGTH, zR / i, M2=M2) for i in h]) * h / zR / theta - 1
    result = physverify.check_order(h, errors, expected=2, tol=0.05)
    assert result.status == "PASS", str(result)
    _assert_identity(
        [
            ("divergence", lbs.divergence(w0, WAVELENGTH, M2), theta),
            ("focused diameter", lbs.focused_diameter(f, WAVELENGTH, 2 * w0, M2), f * theta),
            ("beam parameter product", lbs.beam_parameter_product(theta, 2 * w0)[0], M2 * WAVELENGTH / np.pi),
        ],
        rtol=1e-12,
    )


@pytest.mark.parametrize("distance", [0.05, 0.1, 0.35])
@pytest.mark.parametrize("f", [0.1, -0.1])
def test_lens_matches_abcd_law(distance, f):
    """[SIEG]: the package counts s as negative for a waist in front of the lens, so s = -distance."""
    w0, M2 = 100e-6, 1.7
    zR = np.pi * w0**2 / (M2 * WAVELENGTH)
    new_distance, new_zR = _through_lens(distance, zR, f)
    _assert_identity(
        [
            ("waist location", lbs.image_distance(w0, WAVELENGTH, -distance, f, M2), new_distance),
            ("magnification", abs(lbs.magnification(w0, WAVELENGTH, -distance, f, M2)), np.sqrt(new_zR / zR)),
        ],
        rtol=1e-10,
    )


def test_artificial_waist_converts_back_to_original_beam():
    """Focus a known beam with the ABCD law; [ISO1 eqs 30-35] must return the original."""
    d0, M2, distance, f, hiatus = 400e-6, 1.7, 0.35, 0.1, 3e-3
    zR = np.pi * d0**2 / (4 * M2 * WAVELENGTH)
    new_distance, new_zR = _through_lens(distance, zR, f)
    new_d0 = d0 * np.sqrt(new_zR / zR)
    focused = np.array([new_d0, new_distance, new_d0 / new_zR, M2, new_zR])
    original, _ = lbs.artificial_to_original(focused, np.zeros(5), f, hiatus)
    _assert_identity([("original beam", original, np.array([d0, distance - hiatus, d0 / zR, M2, zR]))], rtol=1e-10)


def test_artificial_waist_uncertainties_match_numerical_jacobian():
    """Independent input errors combine as sqrt(sum (df/dp_i sigma_i)^2), with f from [ISO1 eqs 30-35]."""
    f = 0.1
    params = np.array([100e-6, 0.12, 10e-3, 1.5, 20e-3])
    sigmas = np.array([2e-6, 3e-3, 0.2e-3, 0.1, 1e-3])

    def iso(p):
        x2 = p[1] - f
        scale = f / np.sqrt(p[4] ** 2 + x2**2)
        return np.array([scale * p[0], scale**2 * x2 + f, p[2] / scale, p[3], scale**2 * p[4]])

    steps = np.diag(1e-5 * params)
    jacobian = np.array([(iso(params + s) - iso(params - s)) / (2 * s.sum()) for s in steps]).T
    expected = np.sqrt(((jacobian * sigmas) ** 2).sum(axis=1))
    _assert_identity([("errors", lbs.artificial_to_original(params, sigmas, f)[1], expected)], rtol=1e-6)


# --------------------------------------------------------------------- M2 fit


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("w0", [1e-3, 1e-4, 1e-5, 1e-6])
def test_fit_recovers_exact_hyperbola(w0, strict):
    """[ISO1 eqs 24-29]: exact diameters must return the parameters that made them."""
    z, d, zR = _hyperbola(w0, 1.3)
    z0 = 5 * zR
    params, _, _ = lbs.M2_fit(z + z0, d, WAVELENGTH, strict=strict)
    _assert_identity([("parameters", params, np.array([2 * w0, z0, 2 * w0 / zR, 1.3, zR]))], rtol=1e-6)


@pytest.mark.parametrize("w0", [1e-4, 1e-6])
@pytest.mark.parametrize("fix_d0", [False, True])
def test_fit_with_known_waist_location_recovers_exact_hyperbola(w0, fix_d0):
    """M2 is dimensionless, so the accuracy of the fit must not depend on the size of the beam."""
    z, d, _ = _hyperbola(w0, 1.3)
    params, _, _ = lbs.M2_fit(z, d, WAVELENGTH, z0=0, d0=2 * w0 if fix_d0 else None)
    _assert_identity([("M2", params[3], 1.3)], rtol=1e-6)


def test_fit_uncertainties_match_scatter():
    """With equal absolute noise on each diameter, reported errors equal the spread of repeated fits."""
    z, d, _ = _hyperbola(1e-4, 1.3)
    rng = np.random.default_rng(0)
    fits = [lbs.M2_fit(z, d + rng.normal(0, 3e-6, len(d)), WAVELENGTH)[:2] for _ in range(500)]
    values, errors = np.array([f[0] for f in fits]), np.array([f[1] for f in fits])
    reported = np.sqrt((errors**2).mean(axis=0))
    # the spread of 500 samples is itself only known to about 3%
    _assert_identity([("reported / scatter", reported / values.std(axis=0), np.ones(5))], rtol=0.15)


def test_relative_fit_uncertainties_match_scatter():
    """[ISO1 clause 9 note 3]: with equal percentage noise, the relative fit reports the true spread."""
    z, d, _ = _hyperbola(1e-4, 1.3)
    rng = np.random.default_rng(0)
    noisy = [d * (1 + rng.normal(0, 0.02, len(d))) for _ in range(500)]
    fits = [lbs.M2_fit(z, each, WAVELENGTH, relative=True)[:2] for each in noisy]
    values, errors = np.array([f[0] for f in fits]), np.array([f[1] for f in fits])
    reported = np.sqrt((errors**2).mean(axis=0))
    _assert_identity([("reported / scatter", reported / values.std(axis=0), np.ones(5))], rtol=0.15)


def test_lens_conserves_fitted_M2():
    """[ISO1 clause 3.16 note 2]: an aberration-free lens leaves the beam propagation ratio unchanged."""
    z, d, zR = _hyperbola(1e-4, 1.7)
    _, new_zR = _through_lens(0.35, zR, 0.1)
    before = lbs.M2_fit(z, d, WAVELENGTH)[0][3]
    after = lbs.M2_fit(z * new_zR / zR, d * np.sqrt(new_zR / zR), WAVELENGTH)[0][3]
    _assert_identity([("M2 after lens", after, before), ("M2", before, 1.7)], rtol=1e-6)


@pytest.mark.parametrize("m", [0, 1, 2])
def test_hermite_gauss_images_give_textbook_M2(m):
    """[SIEG]: the whole chain, images to beam_size() to M2_fit(), gives 2m + 1 for mode HG_m0."""
    w0, pixel = 100e-6, 10e-6
    zR = np.pi * w0**2 / WAVELENGTH
    diameters = []
    for u in ISO_POSITIONS:
        w = w0 * np.sqrt(1 + u**2) / pixel
        diameters.append(lbs.beam_size(_hermite_gauss(m, w, 500, 249.3, 251.1, 0.4))[2:4])
    d_major, d_minor = np.array(diameters, dtype=float).T * pixel
    z = ISO_POSITIONS * zR
    _assert_identity(
        [
            ("M2 along the mode", lbs.M2_fit(z, d_major, WAVELENGTH)[0][3], 2 * m + 1),
            ("M2 across the mode", lbs.M2_fit(z, d_minor, WAVELENGTH)[0][3], 1),
        ],
        rtol=1e-4,
    )
