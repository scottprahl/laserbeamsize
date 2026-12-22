"""Generate the images in README.rst, using the code shown there with local copies of the data."""

from pathlib import Path

import imageio.v3 as iio
import matplotlib.pyplot as plt
import numpy as np

import laserbeamsize as lbs

IMAGES = Path(__file__).resolve().parent


def save(name):
    """Save the current figure in docs/images."""
    plt.savefig(IMAGES / name, bbox_inches="tight")
    plt.close("all")
    print(f"wrote {IMAGES / name}")


def make_hene_report():
    """Analysis of a HeNe beam."""
    beam = iio.imread(IMAGES / "t-hene.pgm")
    lbs.plot_image_analysis(beam, iso_noise=False, crop=True)
    save("hene-report.png")


def make_tem02():
    """Analysis of a TEM02 beam."""
    tem02 = iio.imread(IMAGES / "TEM02_100mm.pgm") >> 4  # 12-bit data stored in 16-bit container
    lbs.plot_image_analysis(tem02, title="TEM$_{02}$ at z=100 mm", pixel_size=3.75, iso_noise=False, crop=True)
    save("tem02.png")


def make_m2fit():
    """Fit of M² to beam radii."""
    lambda1 = 308e-9  # meters
    z1 = np.array(
        [-200, -180, -160, -140, -120, -100, -80, -60, -40, -20, 0] + [20, 40, 60, 80, 99, 120, 140, 160, 180, 200]
    )
    r1 = np.array(
        [416, 384, 366, 311, 279, 245, 216, 176, 151, 120, 101] + [93, 102, 120, 147, 177, 217, 256, 291, 316, 348]
    )
    lbs.M2_radius_plot(z1 * 1e-3, 2 * r1 * 1e-6, lambda1, strict=True)
    save("m2fit.png")


def make_sbmontage_and_sbfit():
    """Montage of a rotated TEM10 beam at several distances, and the fit of M² to its diameters."""
    lambda0 = 632.8e-9  # meters
    z = np.array([247, 251, 259, 266, 281, 292]) * 1e-3  # meters
    filenames = [IMAGES / f"sb_{number * 1e3:.0f}mm_10.pgm" for number in z]

    # the 12-bit pixel images are stored in high-order bits in 16-bit values
    # remove top to eliminate artifact
    tem10 = [(iio.imread(name) >> 4)[200:, :] for name in filenames]

    # find beam in all the images rotated -52° and create arrays of beam diameters
    options = {
        "pixel_size": 3.75,
        "units": "µm",
        "crop": [1400, 1400],
        "z": z,
        "phi_fixed": np.radians(-52),
        "iso_noise": False,
    }
    d_major, d_minor = lbs.plot_image_montage(tem10, **options)
    save("sbmontage.png")

    lbs.M2_diameter_plot(z, d_major * 1e-6, lambda0, d_minor=d_minor * 1e-6)
    save("sbfit.png")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    make_hene_report()
    make_tem02()
    make_m2fit()
    make_sbmontage_and_sbfit()
