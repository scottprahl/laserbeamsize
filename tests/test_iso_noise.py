"""Tests for functions in analysis.py."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import laserbeamsize as lbs

interactive = False


def run_test(h, v, xc, yc, dx, dy, phi, noise=0, ntype="poisson", max_value=255, tol=0.05):
    """Helper for run test."""
    test_img = lbs.image_tools.create_test_image(
        h, v, xc, yc, dx, dy, phi, noise=noise, ntype=ntype, max_value=max_value, rng=0
    )

    result_xc, result_yc, result_dx, result_dy, result_phi = lbs.beam_size(test_img, iso_noise=True)
    erp = np.degrees(phi)
    rp = np.degrees(result_phi)

    if interactive:
        plt.title(f"noise={noise:.1f} pixels, type={ntype}")
        plt.imshow(test_img)
        assert result_dy is not None
        x, y = lbs.image_tools.ellipse_arrays(result_xc, result_yc, result_dx, result_dy, result_phi)
        plt.colorbar()
        plt.plot(x, y)
        plt.show()

    assert np.isclose(result_xc, xc, rtol=tol), f"Expected xc = {xc}, but got {result_xc}"
    assert np.isclose(result_yc, yc, rtol=tol), f"Expected yc = {yc}, but got {result_yc}"
    assert np.isclose(result_dx, dx, rtol=tol), f"Expected dx = {dx}, but got {result_dx}"
    assert np.isclose(result_dy, dy, rtol=tol), f"Expected dy = {dy}, but got {result_dy}"
    assert np.isclose(rp, erp, rtol=tol, atol=4), f"Expected phi = {rp}°, but got {erp}°"


# constant
def test_constant_noise_0():
    """Test constant noise 0."""
    noise = 0
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="constant")


def test_constant_noise_20():
    """Test constant noise 20."""
    noise = 20
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="constant")


def test_constant_noise_50():
    """Test constant noise 50."""
    noise = 50
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="constant")


def test_constant_noise_50a():
    """Test constant noise 50a."""
    noise = 50
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="constant", max_value=4047)


# uniform
def test_uniform_noise_10():
    """Test uniform noise 10."""
    noise = 10
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="uniform", tol=0.1)


def test_uniform_noise_20a():
    """Test uniform noise 20a."""
    noise = 20
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="uniform", max_value=4047)


def test_uniform_noise_50a():
    """Test uniform noise 50a."""
    noise = 50
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="uniform", max_value=4047)


# poisson
def test_poisson_noise_20():
    """Test poisson noise 20."""
    noise = 20
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="poisson", tol=0.12)


def test_poisson_noise_20a():
    """Test poisson noise 20a."""
    noise = 20
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="poisson", max_value=4047)


def test_poisson_noise_50a():
    """Test poisson noise 50a."""
    noise = 50
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="poisson", max_value=4047)


# gaussian
def test_gaussian_noise_20():
    """Test gaussian noise 20, which is too noisy to converge with iso_noise=True."""
    noise = 20
    with pytest.warns(UserWarning, match="did not converge with iso_noise=True"):
        run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="gaussian", tol=0.2)


def test_gaussian_noise_20a():
    """Test gaussian noise 20a."""
    noise = 20
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="gaussian", max_value=4047)


def test_gaussian_noise_50a():
    """Test gaussian noise 50a."""
    noise = 50
    run_test(400, 400, 200, 200, 100, 50, 0, noise, ntype="gaussian", max_value=4047)


# Running the tests
if __name__ == "__main__":
    test_constant_noise_0()
    test_constant_noise_20()
    test_constant_noise_50()
    test_constant_noise_50a()
    test_uniform_noise_10()
    test_uniform_noise_20a()
    test_uniform_noise_50a()
    test_poisson_noise_20()
    test_poisson_noise_20a()
    test_poisson_noise_50a()
    test_gaussian_noise_20()
    test_gaussian_noise_20a()
    test_gaussian_noise_50a()
    print("All tests passed!")


def test_small_beam_in_large_noisy_image():
    """Noise in a large frame must not swamp the initial guess for a small beam."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        beam = lbs.create_test_image(400, 300, 200, 150, 15, 10, 0.5, max_value=1000)
        image = beam + 100 + rng.normal(0, 2, beam.shape)
        _, _, d_major, d_minor, _ = lbs.beam_size(image)
        assert d_minor is not None
        assert np.isclose(d_major, 15, rtol=0.1)
        assert np.isclose(d_minor, 10, rtol=0.1)
