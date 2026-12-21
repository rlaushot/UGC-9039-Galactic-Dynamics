#!/usr/bin/env python3

# Reese Laushot
# AST 4762C
# galaxy project

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.optimize import curve_fit

from project_functions import splinterp, correlation_peak, crosscorr

# use paths relative to this script
folder = Path(__file__).resolve().parent
datadir = folder / "galaxy" / "data"
outdir = folder / "output"
outdir.mkdir(exist_ok=True)

# look at one image of each type
names = [
    "bs324n.fits",
    "bs334n.fits",
    "bs395n.fits",
    "bs397n.fits",
]

labels = ["flat", "bias", "lamp", "galaxy"]

print("Initial image check")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for name, label, ax in zip(names, labels, axes.flat):
    image, header = fits.getdata(datadir / name, header=True)

    good = image[np.isfinite(image)]
    low, high = np.percentile(good, [5, 99])

    plot = ax.imshow(
        image,
        origin="lower",
        cmap="gray",
        vmin=low,
        vmax=high,
        aspect="auto",
    )

    ax.set_title(f"{label}: {name}")
    ax.set_xlabel("x pixel")
    ax.set_ylabel("y pixel")
    fig.colorbar(plot, ax=ax, label="recorded value")

    print(f"\n{label}: {name}")
    print("shape:", image.shape)
    print("exposure time:", header.get("EXPTIME", "not listed"))
    print("minimum:", good.min())
    print("median:", np.median(good))
    print("maximum:", good.max())

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_initial_images.png",
    dpi=200,
)
plt.close()

# step 5 combine bias frames
bias_frames = []

for number in range(334, 344):
    name = f"bs{number}n.fits"
    image = fits.getdata(datadir / name).astype(float)
    bias_frames.append(image)

bias_frames = np.array(bias_frames)
bias = np.median(bias_frames, axis=0)

bias_header = fits.getheader(datadir / "bs334n.fits")
bias_header.add_history("Median combined bias frames bs334n to bs343n")

fits.writeto(
    outdir / "project_reeselaushot_bias.fits",
    bias.astype(np.float32),
    header=bias_header,
    overwrite=True,
)

print("\nStep 5: master bias")
print("number of frames:", len(bias_frames))
print("shape:", bias.shape)
print("median:", np.median(bias))
print("pixel [150, 150]:", bias[150, 150])

# check combined image
plt.figure(figsize=(9, 4))
low, high = np.percentile(bias, [1, 99])

plt.imshow(
    bias,
    origin="lower",
    cmap="gray",
    vmin=low,
    vmax=high,
    aspect="auto",
)

plt.xlabel("x pixel")
plt.ylabel("y pixel")
plt.title("Median combined bias")
plt.colorbar(label="recorded value")
plt.tight_layout()
plt.savefig(outdir / "project_reeselaushot_bias.png", dpi=200)
plt.close()

# step 6 subtract bias and normalize each flat
flat_frames = []
flat_levels = []

# central region avoids dark edges
region = np.s_[30:250, 100:924]

for number in range(324, 334):
    name = f"bs{number}n.fits"
    image = fits.getdata(datadir / name).astype(float)

    image = image - bias
    level = np.median(image[region])

    if not np.isfinite(level) or level <= 0:
        raise ValueError(f"invalid flat normalization: {name}")

    flat_levels.append(level)
    flat_frames.append(image / level)

# combine normalized flats and set central median to one
flat_frames = np.array(flat_frames)
flat = np.median(flat_frames, axis=0)
flat = flat / np.median(flat[region])

flat_header = fits.getheader(datadir / "bs324n.fits")
flat_header.add_history("Subtracted median master bias")
flat_header.add_history("Normalized each flat using rows 30:250, columns 100:924")
flat_header.add_history("Median combined flats bs324n to bs333n")
flat_header.add_history("Renormalized central region to unity")
flat_header["BUNIT"] = "dimensionless"

fits.writeto(
    outdir / "project_reeselaushot_flat.fits",
    flat.astype(np.float32),
    header=flat_header,
    overwrite=True,
)

print("\nStep 6: master flat")
print("number of frames:", len(flat_frames))
print("normalization levels:", np.array(flat_levels))
print("central median:", np.median(flat[region]))
print("pixel [150, 150]:", flat[150, 150])
print("nonpositive pixels:", np.count_nonzero(flat <= 0))

plt.figure(figsize=(9, 4))
low, high = np.percentile(flat[region], [1, 99])

plt.imshow(
    flat,
    origin="lower",
    cmap="gray",
    vmin=low,
    vmax=high,
    aspect="auto",
)

plt.xlabel("x pixel")
plt.ylabel("y pixel")
plt.title("Normalized master flat")
plt.colorbar(label="relative response")
plt.tight_layout()
plt.savefig(outdir / "project_reeselaushot_flat.png", dpi=200)
plt.close()

# step 7 correct galaxy and lamp images
galaxy_raw, galaxy_header = fits.getdata(
    datadir / "bs397n.fits",
    header=True,
)

lamp_raw, lamp_header = fits.getdata(
    datadir / "bs395n.fits",
    header=True,
)

galaxy = (galaxy_raw.astype(float) - bias) / flat
lamp = (lamp_raw.astype(float) - bias) / flat

for header in [galaxy_header, lamp_header]:
    header.add_history("Subtracted median master bias")
    header.add_history("Divided by normalized master flat")

fits.writeto(
    outdir / "project_reeselaushot_galaxy_corrected.fits",
    galaxy.astype(np.float32),
    header=galaxy_header,
    overwrite=True,
)

fits.writeto(
    outdir / "project_reeselaushot_lamp_corrected.fits",
    lamp.astype(np.float32),
    header=lamp_header,
    overwrite=True,
)

print("\nStep 7: corrected images")
print("galaxy pixel [150, 150]:", galaxy[150, 150])
print("lamp pixel [150, 150]:", lamp[150, 150])
print("galaxy finite:", np.all(np.isfinite(galaxy)))
print("lamp finite:", np.all(np.isfinite(lamp)))

# compare raw and corrected images using matching display limits
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

pairs = [
    (galaxy_raw, galaxy, "galaxy"),
    (lamp_raw, lamp, "lamp"),
]

for row, (raw, corrected, label) in enumerate(pairs):
    low, high = np.percentile(raw[region], [5, 99])

    for col, (image, stage) in enumerate([
        (raw, "raw"),
        (corrected, "corrected"),
    ]):
        ax = axes[row, col]

        plot = ax.imshow(
            image,
            origin="lower",
            cmap="gray",
            vmin=low,
            vmax=high,
            aspect="auto",
        )

        ax.set_title(f"{label}: {stage}")
        ax.set_xlabel("x pixel")
        ax.set_ylabel("y pixel")
        fig.colorbar(plot, ax=ax, label="recorded value")

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_image_corrections.png",
    dpi=200,
)
plt.close()

# step 8 find galaxy center from median row brightness
profile = np.median(galaxy, axis=1)
rows = np.arange(len(profile))

# ignore poorly illuminated top and bottom edges
row_low = 20
row_high = 260

clean_profile = profile.copy()
clean_profile[:row_low] = 0
clean_profile[row_high:] = 0

center_row = row_low + np.argmax(profile[row_low:row_high])

print("\nStep 8: galaxy center")
print("usable rows:", row_low, "to", row_high - 1)
print("center row:", center_row)
print("median at center:", profile[center_row])

np.savetxt(
    outdir / "project_reeselaushot_row_profile.txt",
    np.column_stack((rows, profile, clean_profile)),
    header="row median corrected_edge_profile",
    fmt=["%d", "%.6f", "%.6f"],
)

plt.figure(figsize=(9, 5))
plt.plot(rows, clean_profile, label="median across each row")
plt.axvline(
    center_row,
    color="red",
    linestyle="--",
    label=f"center row {center_row}",
)

plt.xlabel("y pixel")
plt.ylabel("median corrected value")
plt.title("Galaxy brightness along slit")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_row_profile.png",
    dpi=200,
)
plt.close()

# step 8 preliminary galaxy limits from row profile
galaxy_low = 50
galaxy_high = 230

print("preliminary galaxy rows:", galaxy_low, "to", galaxy_high - 1)

# step 9 make five-row stripes centered on galaxy
stripe_height = 5
half_stripe = stripe_height // 2

# align stripes so row 139 is in the middle of one
first_row = (
    center_row - half_stripe
    - ((center_row - half_stripe - row_low) // stripe_height)
    * stripe_height
)

nstripes = (row_high - first_row) // stripe_height
last_row = first_row + nstripes * stripe_height

striped_galaxy = np.median(
    galaxy[first_row:last_row].reshape(
        nstripes, stripe_height, galaxy.shape[1]
    ),
    axis=1,
)

stripe_rows = (
    first_row + half_stripe
    + np.arange(nstripes) * stripe_height
)

reference_row = int(
    np.flatnonzero(stripe_rows == center_row)[0]
)

reference_spectrum = striped_galaxy[reference_row].copy()

print("\nStep 9: galaxy stripes")
print("original rows used:", first_row, "to", last_row - 1)
print("striped image shape:", striped_galaxy.shape)
print("reference stripe index:", reference_row)
print("reference original row:", stripe_rows[reference_row])

np.savetxt(
    outdir / "project_reeselaushot_stripe_rows.txt",
    np.column_stack((np.arange(nstripes), stripe_rows)),
    header="stripe_index original_center_row",
    fmt="%d",
)

# show median-combined stripes
plt.figure(figsize=(10, 5))
low, high = np.percentile(striped_galaxy, [5, 99])

plt.imshow(
    striped_galaxy,
    origin="lower",
    cmap="gray",
    vmin=low,
    vmax=high,
    aspect="auto",
)

plt.axhline(reference_row, color="red", linestyle="--")
plt.xlabel("x pixel")
plt.ylabel("stripe index")
plt.title("Galaxy spectra in five-row stripes")
plt.colorbar(label="median corrected value")
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_galaxy_stripes.png",
    dpi=200,
)
plt.close()

# plot spectrum at galaxy center
plt.figure(figsize=(10, 4))
plt.plot(reference_spectrum, linewidth=0.8)
plt.xlabel("x pixel")
plt.ylabel("median corrected value")
plt.title("Galaxy reference spectrum before sky subtraction")
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_reference_spectrum.png",
    dpi=200,
)
plt.close()

# step 10 estimate sky from upper rows away from galaxy
sky_low = 237
sky_high = 257

sky = np.median(galaxy[sky_low:sky_high], axis=0)

# keep original striped image for later shifted sky subtraction
galaxy_sky = striped_galaxy.copy()
galaxy_sky -= sky

print("\nStep 10: initial sky subtraction")
print("sky rows:", sky_low, "to", sky_high - 1)
print("number of sky rows:", sky_high - sky_low)
print("sky spectrum finite:", np.all(np.isfinite(sky)))

np.savetxt(
    outdir / "project_reeselaushot_sky_spectrum.txt",
    np.column_stack((np.arange(len(sky)), sky)),
    header="x_pixel sky_value",
    fmt=["%d", "%.6f"],
)

# compare reference spectrum before and after subtraction
fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(sky, linewidth=0.8)
axes[0].set_title("Sky spectrum from rows 237 to 256")
axes[0].set_xlabel("x pixel")
axes[0].set_ylabel("median corrected value")

axes[1].plot(
    reference_spectrum,
    label="before",
    linewidth=0.8,
)
axes[1].plot(
    galaxy_sky[reference_row],
    label="after",
    linewidth=0.8,
)
axes[1].set_title("Galaxy reference spectrum")
axes[1].set_xlabel("x pixel")
axes[1].set_ylabel("corrected value")
axes[1].legend()

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_sky_spectrum.png",
    dpi=200,
)
plt.close()

# inspect remaining galaxy lines and sky residuals
plt.figure(figsize=(10, 5))
low, high = np.percentile(galaxy_sky, [5, 99])

plt.imshow(
    galaxy_sky,
    origin="lower",
    cmap="gray",
    vmin=low,
    vmax=high,
    aspect="auto",
)

plt.xlabel("x pixel")
plt.ylabel("stripe index")
plt.title("Galaxy after initial sky subtraction")
plt.colorbar(label="sky-subtracted value")
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_initial_sky_subtraction.png",
    dpi=200,
)
plt.close()

# step 11 use same stripes for lamp
striped_lamp = np.median(
    lamp[first_row:last_row].reshape(
        nstripes, stripe_height, lamp.shape[1]
    ),
    axis=1,
)

lamp_reference = striped_lamp[reference_row].copy()

print("\nStep 11: lamp stripes")
print("striped lamp shape:", striped_lamp.shape)
print("reference stripe index:", reference_row)
print("reference original row:", stripe_rows[reference_row])
print("lamp spectra finite:", np.all(np.isfinite(striped_lamp)))

np.savetxt(
    outdir / "project_reeselaushot_lamp_reference.txt",
    np.column_stack((
        np.arange(len(lamp_reference)),
        lamp_reference,
    )),
    header="x_pixel lamp_value",
    fmt=["%d", "%.6f"],
)

fig, axes = plt.subplots(2, 1, figsize=(10, 8))

low, high = np.percentile(striped_lamp, [5, 99])

plot = axes[0].imshow(
    striped_lamp,
    origin="lower",
    cmap="gray",
    vmin=low,
    vmax=high,
    aspect="auto",
)

axes[0].axhline(reference_row, color="red", linestyle="--")
axes[0].set_xlabel("x pixel")
axes[0].set_ylabel("stripe index")
axes[0].set_title("Lamp spectra in five-row stripes")
fig.colorbar(plot, ax=axes[0], label="median corrected value")

axes[1].plot(lamp_reference, linewidth=0.8)
axes[1].set_xlabel("x pixel")
axes[1].set_ylabel("median corrected value")
axes[1].set_title("Lamp reference spectrum")

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_lamp_stripes.png",
    dpi=200,
)
plt.close()

# step 1 check interpolation and a small shift
xold = np.linspace(-2, 2, 5)
yold = np.exp(-xold**2 / 2)

xnew = np.linspace(-2, 2, 21)
ynew = splinterp(xnew, xold, yold)

shift = -0.2
shifted = splinterp(xnew - shift, xold, yold)

print("\nStep 1: spline interpolation")
print("original points:", len(xold))
print("interpolated points:", len(xnew))
print("requested shift:", shift)

# run the shifted-grid example requested in step 1
example_xnew = np.linspace(-2, 2, 21) + shift
example_ynew = splinterp(example_xnew, xold, yold)

print("Requested example x positions:")
print(example_xnew)
print("Requested example interpolated values:")
print(example_ynew)

plt.figure(figsize=(8, 5))
plt.plot(xold, yold, "o", label="original points")
plt.plot(xnew, ynew, label="interpolated")
plt.plot(xnew, shifted, "--", label="shifted left by 0.2")
plt.xlabel("x")
plt.ylabel("Gaussian value")
plt.title("Spline interpolation and shifting")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_interpolation.png",
    dpi=200,
)
plt.close()

# step 2 compare interpolation with a known curve
test_x = np.linspace(-5, 5, 41)
fine_x = np.linspace(-4.5, 4.5, 901)


def test_curve(x):
    """Return two Gaussian peaks with different heights and widths."""
    return (
        np.exp(-0.5 * ((x + 1.2) / 0.7)**2)
        + 0.6 * np.exp(-0.5 * ((x - 1.5) / 0.45)**2)
    )


test_y = test_curve(test_x)
expected = test_curve(fine_x)
interpolated = splinterp(fine_x, test_x, test_y)

test_shift = 0.37
expected_shifted = test_curve(fine_x - test_shift)
interpolated_shifted = splinterp(
    fine_x - test_shift, test_x, test_y
)

error = interpolated - expected
shift_error = interpolated_shifted - expected_shifted

print("\nStep 2: interpolation accuracy")
print("test shift:", test_shift)
print("interpolation RMS error:", np.sqrt(np.mean(error**2)))
print("interpolation maximum error:", np.max(np.abs(error)))
print("shift RMS error:", np.sqrt(np.mean(shift_error**2)))
print("shift maximum error:", np.max(np.abs(shift_error)))

fig, axes = plt.subplots(2, 1, figsize=(9, 7))

axes[0].plot(
    fine_x, expected_shifted,
    label="exact shifted curve"
)
axes[0].plot(
    fine_x, interpolated_shifted, "--",
    label="spline shifted curve"
)
axes[0].set_ylabel("value")
axes[0].set_title("Accuracy test with two different peaks")
axes[0].legend()

axes[1].plot(fine_x, error, label="interpolation error")
axes[1].plot(fine_x, shift_error, label="shift error")
axes[1].axhline(0, color="black", linewidth=0.5)
axes[1].set_xlabel("x")
axes[1].set_ylabel("calculated minus exact")
axes[1].legend()

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_interpolation_test.png",
    dpi=200,
)
plt.close()

import warnings
from scipy.signal import correlate, correlation_lags
from scipy.optimize import curve_fit

# step 4 test several shifts with and without noise
test_pixels = np.arange(256, dtype=float)


def test_spectrum(x):
    """Return three different spectral lines on a constant background."""
    return (
        5
        + 10 * np.exp(-0.5 * ((x - 55) / 2.5)**2)
        + 7 * np.exp(-0.5 * ((x - 119) / 4)**2)
        + 12 * np.exp(-0.5 * ((x - 187) / 3)**2)
    )


test_reference = test_spectrum(test_pixels)
known_shifts = [-3.47, -0.37, 0, 0.37, 4.28]
rng = np.random.default_rng(4762)
test_results = []

print("\nStep 4: cross-correlation accuracy")
print("noise   actual     measured   error      good fit")

for noise in (0, 0.15):
    for actual in known_shifts:
        test_data = test_spectrum(test_pixels - actual)
        test_data += rng.normal(0, noise, test_data.size)

        measured, goodfit, test_lags, test_correlation = crosscorr(
            test_data,
            test_reference,
            oversample=10,
            maxlag=10
        )

        error = measured - actual
        test_results.append(
            [noise, actual, measured, error, int(goodfit)]
        )

        print(
            f"{noise:5.2f}  {actual:8.3f}  "
            f"{measured:9.5f}  {error:9.5f}  {goodfit}"
        )

test_results = np.array(test_results)

for noise in (0, 0.15):
    errors = test_results[test_results[:, 0] == noise, 3]

    print(
        f"RMS shift error with noise {noise}:",
        np.sqrt(np.mean(errors**2)),
        "pixels"
    )

np.savetxt(
    outdir / "project_reeselaushot_crosscorr_test.txt",
    test_results,
    header="noise actual_shift measured_shift error goodfit",
    fmt="%.6f"
)

fig, axes = plt.subplots(2, 1, figsize=(9, 7))

axes[0].plot(
    test_pixels, test_reference,
    label="reference"
)
axes[0].plot(
    test_pixels, test_data,
    label="shifted noisy spectrum"
)
axes[0].set_xlabel("x pixel")
axes[0].set_ylabel("value")
axes[0].set_title("Test spectra: final case")
axes[0].legend()

axes[1].plot(test_lags, test_correlation)
axes[1].axvline(
    actual, color="black", linestyle="--",
    label=f"actual shift {actual:.2f}"
)
axes[1].axvline(
    measured, color="red", linestyle=":",
    label=f"measured shift {measured:.3f}"
)
axes[1].set_xlabel("shift in original pixels")
axes[1].set_ylabel("normalized correlation")
axes[1].set_title("Cross-correlation peak")
axes[1].legend()

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_crosscorr_test.png",
    dpi=200
)
plt.close()

# step 12 compare instrumental shifts with the initial galaxy shifts
lamp_shifts = np.zeros(nstripes)
galaxy_shifts_initial = np.zeros(nstripes)
lamp_goodfits = np.zeros(nstripes, dtype=bool)
galaxy_goodfits = np.zeros(nstripes, dtype=bool)

galaxy_reference_initial = galaxy_sky[reference_row].copy()

for index in range(nstripes):
    lamp_shifts[index], lamp_goodfits[index], _, _ = crosscorr(
        striped_lamp[index],
        lamp_reference,
        oversample=10,
        maxlag=10
    )

    (
        galaxy_shifts_initial[index],
        galaxy_goodfits[index],
        _,
        _
    ) = crosscorr(
        galaxy_sky[index],
        galaxy_reference_initial,
        oversample=10,
        maxlag=10
    )

print("\nStep 12: initial spectral shifts")
print("All shifts are in original x pixels")
print("original row   lamp shift   galaxy shift   lamp fit   galaxy fit")

for index in range(nstripes):
    print(
        f"{stripe_rows[index]:12d}  "
        f"{lamp_shifts[index]:11.5f}  "
        f"{galaxy_shifts_initial[index]:13.5f}  "
        f"{str(lamp_goodfits[index]):>8}  "
        f"{str(galaxy_goodfits[index]):>10}"
    )

print("Good lamp fits:", np.sum(lamp_goodfits), "of", nstripes)
print("Good galaxy fits:", np.sum(galaxy_goodfits), "of", nstripes)

np.savetxt(
    outdir / "project_reeselaushot_initial_shifts.txt",
    np.column_stack((
        stripe_rows,
        lamp_shifts,
        galaxy_shifts_initial,
        lamp_goodfits,
        galaxy_goodfits
    )),
    header="original_row lamp_shift_pix galaxy_shift_pix lamp_goodfit galaxy_goodfit",
    fmt=["%d", "%.6f", "%.6f", "%d", "%d"]
)

plt.figure(figsize=(9, 5))
plt.plot(
    stripe_rows, lamp_shifts, "o-",
    label="lamp: instrumental shift"
)
plt.plot(
    stripe_rows, galaxy_shifts_initial, ".-",
    label="galaxy: initial sky subtraction"
)

bad_lamp = ~lamp_goodfits
bad_galaxy = ~galaxy_goodfits

plt.scatter(
    stripe_rows[bad_lamp],
    lamp_shifts[bad_lamp],
    marker="x", color="red", label="failed lamp fit"
)
plt.scatter(
    stripe_rows[bad_galaxy],
    galaxy_shifts_initial[bad_galaxy],
    marker="x", color="black", label="failed galaxy fit"
)

plt.axhline(0, color="gray", linewidth=0.7)
plt.axvline(center_row, color="gray", linestyle="--")
plt.xlabel("original y pixel")
plt.ylabel("shift relative to reference (x pixels)")
plt.title("Instrumental and initial galaxy shifts")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_initial_shifts.png",
    dpi=200
)
plt.close()

# step 13 account for the instrumental shift before subtracting sky
sky_stripes = (
    (stripe_rows - half_stripe >= sky_low)
    & (stripe_rows + half_stripe < sky_high)
)

sky_lamp_shift = np.mean(lamp_shifts[sky_stripes])
sky_offsets = lamp_shifts - sky_lamp_shift

pixels = np.arange(striped_galaxy.shape[1], dtype=float)

# use the same valid columns for every stripe without extrapolating
largest_offset = np.max(np.abs(sky_offsets))
edge = int(np.ceil(largest_offset))
valid_columns = (
    (pixels >= edge)
    & (pixels <= pixels[-1] - edge)
)

galaxy_sky_final = np.full(striped_galaxy.shape, np.nan)

for index in range(nstripes):
    shifted_sky = splinterp(
        pixels[valid_columns] - sky_offsets[index],
        pixels,
        sky
    )

    galaxy_sky_final[index, valid_columns] = (
        striped_galaxy[index, valid_columns] - shifted_sky
    )

# calculate the requested original-image pixel separately
pixel_offset = np.interp(150, stripe_rows, sky_offsets)
pixel_sky = splinterp(
    np.array([150 - pixel_offset]),
    pixels,
    sky
)[0]

print("\nStep 13: shift-corrected sky subtraction")
print("Sky stripe center rows:", stripe_rows[sky_stripes])
print("Mean lamp shift in sky region:", sky_lamp_shift, "pixels")
print("Smallest sky offset:", np.min(sky_offsets), "pixels")
print("Largest sky offset:", np.max(sky_offsets), "pixels")
print("Excluded columns at each edge:", edge)
print(
    "Original pixel [150, 150] after sky subtraction:",
    galaxy[150, 150] - pixel_sky
)
print(
    "Usable corrected spectra finite:",
    np.all(np.isfinite(galaxy_sky_final[:, valid_columns]))
)

header = galaxy_header.copy()
header.add_history("Median combined in five-row spatial stripes")
header.add_history("Sky shifted using relative lamp correlation offsets")
header.add_history("Columns outside common interpolation range set to NaN")

fits.writeto(
    outdir / "project_reeselaushot_galaxy_sky_corrected.fits",
    galaxy_sky_final.astype(np.float32),
    header=header,
    overwrite=True
)

np.savetxt(
    outdir / "project_reeselaushot_sky_offsets.txt",
    np.column_stack((stripe_rows, sky_offsets)),
    header="original_row sky_offset_x_pixels",
    fmt=["%d", "%.6f"]
)

# show the region containing several curved emission lines
fig, axes = plt.subplots(
    2, 1, figsize=(11, 8), sharex=True, sharey=True
)

for ax, image, title in zip(
    axes,
    (galaxy_sky, galaxy_sky_final),
    ("Initial sky subtraction", "Shift-corrected sky subtraction")
):
    plot = ax.imshow(
        image,
        origin="lower",
        aspect="auto",
        cmap="gray",
        vmin=-5,
        vmax=70
    )
    ax.set_xlim(380, 750)
    ax.set_ylabel("stripe index")
    ax.set_title(title)
    fig.colorbar(plot, ax=ax, label="sky-subtracted value")

axes[-1].set_xlabel("x pixel")
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_improved_sky_subtraction.png",
    dpi=200
)
plt.close()

# step 14 measure galaxy shifts after improved sky subtraction
final_spectra = galaxy_sky_final[:, valid_columns]
final_reference = final_spectra[reference_row].copy()

galaxy_shifts_final = np.zeros(nstripes)
final_goodfits = np.zeros(nstripes, dtype=bool)

for index in range(nstripes):
    (
        galaxy_shifts_final[index],
        final_goodfits[index],
        _,
        _
    ) = crosscorr(
        final_spectra[index],
        final_reference,
        oversample=10,
        maxlag=15
    )

# these are preliminary spatial limits, not a guarantee of reliable shifts
galaxy_region = (
    (stripe_rows >= 50)
    & (stripe_rows < 230)
)

near_limit = np.abs(galaxy_shifts_final) >= 14.8
usable_shifts = galaxy_region & final_goodfits & ~near_limit

print("\nStep 14: galaxy shifts after sky correction")
print("Shifts are in original x pixels")
print("original row   shift       good fit   in galaxy region")

for index in range(nstripes):
    print(
        f"{stripe_rows[index]:12d}  "
        f"{galaxy_shifts_final[index]:10.5f}  "
        f"{str(final_goodfits[index]):>8}  "
        f"{str(galaxy_region[index]):>16}"
    )

print("Good peak fits:", np.sum(final_goodfits), "of", nstripes)
print("Preliminary usable shifts:", np.sum(usable_shifts))
print("Rows near search limit:", stripe_rows[near_limit])

np.savetxt(
    outdir / "project_reeselaushot_final_galaxy_shifts.txt",
    np.column_stack((
        stripe_rows,
        galaxy_shifts_final,
        final_goodfits,
        galaxy_region,
        usable_shifts
    )),
    header="original_row shift_pix goodfit galaxy_region preliminary_usable",
    fmt=["%d", "%.6f", "%d", "%d", "%d"]
)

fig, axes = plt.subplots(2, 1, figsize=(10, 8))

axes[0].plot(
    stripe_rows, galaxy_shifts_initial, ".--",
    label="initial sky subtraction"
)
axes[0].plot(
    stripe_rows, galaxy_shifts_final, ".-",
    label="shift-corrected sky subtraction"
)
axes[0].set_title("Galaxy shifts across the full slit")
axes[0].legend()

axes[1].plot(
    stripe_rows[galaxy_region],
    galaxy_shifts_final[galaxy_region],
    "o-",
    label="preliminary galaxy region"
)

flagged = galaxy_region & ~usable_shifts
axes[1].scatter(
    stripe_rows[flagged],
    galaxy_shifts_final[flagged],
    marker="x",
    color="red",
    label="failed fit or search-limit peak"
)
axes[1].set_title("Galaxy region before final quality checks")
axes[1].legend()

for ax in axes:
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.axvline(center_row, color="gray", linestyle="--")
    ax.set_xlabel("original y pixel")
    ax.set_ylabel("shift relative to reference (x pixels)")

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_final_galaxy_shifts.png",
    dpi=200
)
plt.close()

# step 14 check shifts using the strong curved galaxy line
line_columns = (pixels >= 395) & (pixels <= 465)
line_reference = galaxy_sky_final[reference_row, line_columns].copy()

line_shifts = np.zeros(nstripes)
line_goodfits = np.zeros(nstripes, dtype=bool)

for index in range(nstripes):
    (
        line_shifts[index],
        line_goodfits[index],
        _,
        _
    ) = crosscorr(
        galaxy_sky_final[index, line_columns],
        line_reference,
        oversample=10,
        maxlag=15
    )

print("\nStep 14: individual-line check")
print("original row   full spectrum   galaxy line   line fit")

for index in np.flatnonzero(galaxy_region):
    print(
        f"{stripe_rows[index]:12d}  "
        f"{galaxy_shifts_final[index]:13.5f}  "
        f"{line_shifts[index]:12.5f}  "
        f"{str(line_goodfits[index]):>8}"
    )

np.savetxt(
    outdir / "project_reeselaushot_line_shift_check.txt",
    np.column_stack((
        stripe_rows,
        galaxy_shifts_final,
        line_shifts,
        line_goodfits
    )),
    header="original_row full_shift_pix line_shift_pix line_goodfit",
    fmt=["%d", "%.6f", "%.6f", "%d"]
)

plt.figure(figsize=(10, 5))

plt.plot(
    stripe_rows[galaxy_region],
    galaxy_shifts_final[galaxy_region],
    "o-",
    label="full spectrum"
)
plt.plot(
    stripe_rows[galaxy_region],
    line_shifts[galaxy_region],
    ".--",
    label="strong galaxy line"
)

failed = galaxy_region & ~line_goodfits
plt.scatter(
    stripe_rows[failed],
    line_shifts[failed],
    marker="x",
    color="red",
    label="failed line fit"
)

plt.axhline(0, color="gray", linewidth=0.7)
plt.axvline(center_row, color="gray", linestyle="--")
plt.xlabel("original y pixel")
plt.ylabel("shift relative to reference (x pixels)")
plt.title("Checking galaxy shifts with one emission line")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_line_shift_check.png",
    dpi=200
)
plt.close()

# step 15 remove the instrumental shift relative to the center
lamp_relative = lamp_shifts - lamp_shifts[reference_row]
rotation_shifts = galaxy_shifts_final - lamp_relative

# keep a provisional interior range and retain the fit quality checks
rotation_region = (
    (stripe_rows >= 64)
    & (stripe_rows <= 219)
)

rotation_good = (
    rotation_region
    & final_goodfits
    & lamp_goodfits
    & ~near_limit
)

print("\nStep 15: instrument-corrected galaxy shifts")
print("Shifts are in original x pixels")
print("Provisional row range: 64 to 219")
print("Accepted shifts:", np.sum(rotation_good))
print(
    "Rows excluded by fit checks:",
    stripe_rows[rotation_region & ~rotation_good]
)
print("Center shift:", rotation_shifts[reference_row])

np.savetxt(
    outdir / "project_reeselaushot_rotation_shifts.txt",
    np.column_stack((
        stripe_rows,
        galaxy_shifts_final,
        lamp_relative,
        rotation_shifts,
        rotation_good
    )),
    header="original_row galaxy_shift_pix lamp_shift_pix corrected_shift_pix accepted",
    fmt=["%d", "%.6f", "%.6f", "%.6f", "%d"]
)

# leave gaps where fits failed instead of connecting through them
before = np.where(rotation_good, galaxy_shifts_final, np.nan)
after = np.where(rotation_good, rotation_shifts, np.nan)

plt.figure(figsize=(10, 5))
plt.plot(
    stripe_rows, before, "o--",
    label="before instrumental correction"
)
plt.plot(
    stripe_rows, after, ".-",
    label="after instrumental correction"
)
plt.axhline(0, color="gray", linewidth=0.7)
plt.axvline(center_row, color="gray", linestyle="--")
plt.xlabel("original y pixel")
plt.ylabel("shift relative to center (x pixels)")
plt.title("Galaxy shifts after instrumental correction")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_rotation_shifts.png",
    dpi=200
)
plt.close()

# step 17 fit lamp lines and check the wavelength calibration
peak_guesses = [40, 141, 321, 646, 700, 802, 977, 1018]

known_wavelengths = np.array([
    6532.882,
    6598.953,
    6717.043,
    6929.467,
    6965.430,
    7032.413,
    7147.041,
    7173.938
])

line_centers = []

for guess in peak_guesses:
    nearby = np.abs(pixels - guess) <= 6
    fit_x = pixels[nearby]
    fit_y = lamp_reference[nearby]

    parameters, covariance = curve_fit(
        correlation_peak,
        fit_x,
        fit_y,
        p0=[
            np.ptp(fit_y),
            fit_x[np.argmax(fit_y)],
            1.5,
            np.min(fit_y)
        ],
        bounds=(
            [0, guess - 4, 0.2, -np.inf],
            [np.inf, guess + 4, 5, np.inf]
        ),
        maxfev=10000
    )

    line_centers.append(parameters[1])

line_centers = np.array(line_centers)

# use two lines for calibration and check the remaining lines
# use the first and last identified lines for the two-line dispersion
dispersion = (
    (known_wavelengths[-1] - known_wavelengths[0])
    / (line_centers[-1] - line_centers[0])
)

wavelength_zero = (
    known_wavelengths[0] - dispersion * line_centers[0]
)

wavelength = wavelength_zero + dispersion * pixels

predicted_wavelengths = (
    wavelength_zero + dispersion * line_centers
)

wavelength_residuals = (
    predicted_wavelengths - known_wavelengths
)

print("\nStep 17: candidate wavelength calibration")
print("Dispersion:", dispersion, "angstroms per pixel")
print("Wavelength at pixel 0:", wavelength_zero, "angstroms")
print("fitted pixel   known wavelength   predicted wavelength   residual")

for center, known, predicted, residual in zip(
    line_centers,
    known_wavelengths,
    predicted_wavelengths,
    wavelength_residuals
):
    print(
        f"{center:12.5f}  {known:16.5f}  "
        f"{predicted:20.5f}  {residual:10.5f}"
    )

np.savetxt(
    outdir / "project_reeselaushot_wavelength_checks.txt",
    np.column_stack((
        line_centers,
        known_wavelengths,
        predicted_wavelengths,
        wavelength_residuals
    )),
    header="pixel known_angstrom predicted_angstrom residual_angstrom",
    fmt="%.6f"
)

plt.figure(figsize=(11, 5))
plt.plot(wavelength, lamp_reference, linewidth=0.8)

for center, known in zip(line_centers, known_wavelengths):
    plt.axvline(known, color="red", linestyle=":", alpha=0.6)
    plt.text(
        known,
        1.05 * lamp_reference[int(round(center))],
        f"{known:.3f}",
        rotation=90,
        fontsize=9
    )

plt.xlabel("candidate wavelength (angstroms)")
plt.ylabel("median corrected lamp value")
plt.title("Lamp wavelength identification check")
plt.ylim(top=1.25 * np.max(lamp_reference))
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_wavelength_check.png",
    dpi=200
)
plt.close()

# step 17 check whether a quadratic describes the wavelength scale better
linear_coeff = np.polyfit(line_centers, known_wavelengths, 1)
quadratic_coeff = np.polyfit(line_centers, known_wavelengths, 2)

linear_residuals = (
    np.polyval(linear_coeff, line_centers) - known_wavelengths
)
quadratic_residuals = (
    np.polyval(quadratic_coeff, line_centers) - known_wavelengths
)

# leave each line out in turn to test predictions rather than only fit residuals
prediction_errors = np.zeros((2, len(line_centers)))

for index in range(len(line_centers)):
    keep = np.arange(len(line_centers)) != index

    for degree in (1, 2):
        coefficients = np.polyfit(
            line_centers[keep],
            known_wavelengths[keep],
            degree
        )

        prediction_errors[degree - 1, index] = (
            np.polyval(coefficients, line_centers[index])
            - known_wavelengths[index]
        )

print("\nStep 17: wavelength model comparison")
print(
    "Linear fit RMS:",
    np.sqrt(np.mean(linear_residuals**2)),
    "angstroms"
)
print(
    "Quadratic fit RMS:",
    np.sqrt(np.mean(quadratic_residuals**2)),
    "angstroms"
)
print(
    "Linear leave-one-out RMS:",
    np.sqrt(np.mean(prediction_errors[0]**2)),
    "angstroms"
)
print(
    "Quadratic leave-one-out RMS:",
    np.sqrt(np.mean(prediction_errors[1]**2)),
    "angstroms"
)
print("Quadratic coefficients:", quadratic_coeff)

np.savetxt(
    outdir / "project_reeselaushot_wavelength_model_check.txt",
    np.column_stack((
        line_centers,
        known_wavelengths,
        linear_residuals,
        quadratic_residuals,
        prediction_errors.T
    )),
    header="pixel wavelength_A linear_residual_A quadratic_residual_A linear_prediction_error_A quadratic_prediction_error_A",
    fmt="%.6f"
)

plt.figure(figsize=(9, 5))
plt.plot(
    known_wavelengths, linear_residuals,
    "o-", label="linear fit"
)
plt.plot(
    known_wavelengths, quadratic_residuals,
    "o-", label="quadratic fit"
)
plt.axhline(0, color="gray", linewidth=0.7)
plt.xlabel("known wavelength (angstroms)")
plt.ylabel("fitted minus known wavelength (angstroms)")
plt.title("Wavelength calibration residuals")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_wavelength_residuals.png",
    dpi=200
)
plt.close()

# step 18 find the central galaxy line on the calibrated wavelength scale
wavelength = np.polyval(quadratic_coeff, pixels)

center_columns = (pixels >= 410) & (pixels <= 435)
center_x = pixels[center_columns]
center_y = galaxy_sky_final[reference_row, center_columns]

center_parameters, center_covariance = curve_fit(
    correlation_peak,
    center_x,
    center_y,
    p0=[
        np.ptp(center_y),
        center_x[np.argmax(center_y)],
        2,
        np.median(center_y)
    ],
    bounds=(
        [0, 410, 0.3, -np.inf],
        [np.inf, 435, 10, np.inf]
    ),
    maxfev=10000
)

galaxy_line_pixel = center_parameters[1]
galaxy_line_wavelength = np.polyval(
    quadratic_coeff, galaxy_line_pixel
)

local_dispersion = (
    2 * quadratic_coeff[0] * galaxy_line_pixel
    + quadratic_coeff[1]
)

print("\nStep 18: central galaxy line")
print("Fitted center:", galaxy_line_pixel, "pixels")
print("Fitted width:", center_parameters[2], "pixels")
print("Observed wavelength:", galaxy_line_wavelength, "angstroms")
print("Local dispersion:", local_dispersion, "angstroms per pixel")

plt.figure(figsize=(8, 5))
plt.plot(center_x, center_y, "o", label="central galaxy spectrum")

fine_center_x = np.linspace(center_x[0], center_x[-1], 300)
plt.plot(
    fine_center_x,
    correlation_peak(fine_center_x, *center_parameters),
    label="Gaussian fit"
)

plt.xlabel("x pixel")
plt.ylabel("sky-subtracted value")
plt.title("Central galaxy emission-line fit")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_central_line_fit.png",
    dpi=200
)
plt.close()

np.savetxt(
    outdir / "project_reeselaushot_wavelength_solution.txt",
    quadratic_coeff,
    header="quadratic coefficients: wavelength_A = a*x_pixel**2 + b*x_pixel + c"
)

# step 18 convert corrected pixel shifts into line-of-sight velocities
speed_of_light = 299792.458  # km/s

# zero the central reference and apply the wavelength solution
centered_shifts = (
    rotation_shifts - rotation_shifts[reference_row]
)

shifted_wavelengths = np.polyval(
    quadratic_coeff,
    galaxy_line_pixel + centered_shifts
)

wavelength_shifts = (
    shifted_wavelengths - galaxy_line_wavelength
)

# use the observed central wavelength for motion relative to the galaxy center
velocity = (
    speed_of_light * wavelength_shifts / galaxy_line_wavelength
)

print("\nStep 18: line-of-sight velocities")
print("Center velocity:", velocity[reference_row], "km/s")
print("Minimum accepted velocity:", np.min(velocity[rotation_good]), "km/s")
print("Maximum accepted velocity:", np.max(velocity[rotation_good]), "km/s")

np.savetxt(
    outdir / "project_reeselaushot_velocities.txt",
    np.column_stack((
        stripe_rows,
        centered_shifts,
        wavelength_shifts,
        velocity,
        rotation_good
    )),
    header="original_row shift_pix wavelength_shift_A velocity_km_s accepted",
    fmt=["%d", "%.6f", "%.6f", "%.6f", "%d"]
)

plt.figure(figsize=(9, 5))
plt.plot(
    stripe_rows,
    np.where(rotation_good, velocity, np.nan),
    "o-"
)
plt.axhline(0, color="gray", linewidth=0.7)
plt.axvline(center_row, color="gray", linestyle="--")
plt.xlabel("original y pixel")
plt.ylabel("line-of-sight velocity relative to center (km/s)")
plt.title("Provisional galaxy rotation curve")
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_velocity.png",
    dpi=200
)
plt.close()

# step 19 fit a cubic to the accepted velocities and inspect the residuals
fit_rows = stripe_rows[rotation_good]
fit_positions = fit_rows - center_row
fit_velocities = velocity[rotation_good]

velocity_coeff = np.polyfit(
    fit_positions, fit_velocities, 3
)

fitted_velocity = np.polyval(
    velocity_coeff, fit_positions
)

velocity_residuals = fit_velocities - fitted_velocity

residual_std = np.std(velocity_residuals, ddof=1)

# account for the four fitted polynomial coefficients
velocity_scatter = np.sqrt(
    np.sum(velocity_residuals**2)
    / (len(fit_velocities) - 4)
)

print("\nStep 19: velocity fit")
print("Polynomial degree: 3")
print("Number of fitted points:", len(fit_velocities))
print("Residual standard deviation:", residual_std, "km/s")
print("Degrees-of-freedom corrected scatter:", velocity_scatter, "km/s")
print("Cubic coefficients:", velocity_coeff)

np.savetxt(
    outdir / "project_reeselaushot_velocity_residuals.txt",
    np.column_stack((
        fit_rows,
        fit_velocities,
        fitted_velocity,
        velocity_residuals
    )),
    header="original_row measured_km_s fitted_km_s residual_km_s",
    fmt=["%d", "%.6f", "%.6f", "%.6f"]
)

smooth_positions = np.linspace(
    fit_positions.min(), fit_positions.max(), 500
)

fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

axes[0].plot(
    fit_positions, fit_velocities,
    "o", label="accepted measurements"
)
axes[0].plot(
    smooth_positions,
    np.polyval(velocity_coeff, smooth_positions),
    label="cubic fit"
)
axes[0].set_ylabel("line-of-sight velocity (km/s)")
axes[0].set_title("Velocity fit and residuals")
axes[0].legend()

axes[1].plot(fit_positions, velocity_residuals, "o")
axes[1].axhline(0, color="gray", linewidth=0.7)
axes[1].axhline(
    velocity_scatter, color="red", linestyle="--",
    label="plus/minus residual scatter"
)
axes[1].axhline(
    -velocity_scatter, color="red", linestyle="--"
)
axes[1].set_xlabel("y offset from center (original pixels)")
axes[1].set_ylabel("measured minus fitted (km/s)")
axes[1].legend()

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_velocity_fit.png",
    dpi=200
)
plt.close()

# step 20 estimate distance using the supplied systemic velocity
systemic_velocity = 10100.0  # km/s
hubble_constant = 67.0  # km/s/Mpc

distance_mpc = systemic_velocity / hubble_constant

print("\nStep 20: galaxy distance")
print("Systemic velocity:", systemic_velocity, "km/s")
print("Hubble constant:", hubble_constant, "km/s/Mpc")
print("Estimated distance:", distance_mpc, "Mpc")

np.savetxt(
    outdir / "project_reeselaushot_distance.txt",
    [[systemic_velocity, hubble_constant, distance_mpc]],
    header="systemic_velocity_km_s H0_km_s_Mpc distance_Mpc",
    fmt="%.6f"
)

# step 21 inspect the header for the spatial pixel scale
print("\nStep 21: spatial scale header check")

for key in galaxy_header:
    if any(word in key.upper() for word in (
        "SCALE", "CDELT", "CD1_", "CD2_", "BIN", "SECPIX"
    )):
        print(key, "=", galaxy_header[key], "/", galaxy_header.comments[key])

# step 21 check spatial scale units and image binning
print("\nStep 21: scale and binning details")

for key in galaxy_header:
    if any(word in key.upper() for word in (
        "SCALE", "BIN", "CTYPE", "CUNIT", "CCDSEC",
        "DATASEC", "DETSIZE", "INSTRUME"
    )):
        print(
            key, "=", galaxy_header[key],
            "/", galaxy_header.comments[key]
        )

# step 21 convert original pixel offsets to projected distances
pixel_scale = float(galaxy_header["CCDSCALE"])  # arcseconds per pixel
arcsec_per_radian = 180 * 3600 / np.pi

kpc_per_pixel = (
    distance_mpc * 1000 * pixel_scale / arcsec_per_radian
)

position_kpc = (stripe_rows - center_row) * kpc_per_pixel
radius_kpc = np.abs(position_kpc)

# assigned half-pixel position uncertainty with the center held fixed
position_error_kpc = 0.5 * kpc_per_pixel

print("\nStep 21: projected spatial distances")
print("Spatial scale:", pixel_scale, "arcseconds per pixel")
print("Physical scale:", kpc_per_pixel, "kpc per pixel")
print("Half-pixel uncertainty:", position_error_kpc, "kpc")
print(
    "Accepted position range:",
    np.min(position_kpc[rotation_good]),
    "to",
    np.max(position_kpc[rotation_good]),
    "kpc"
)

np.savetxt(
    outdir / "project_reeselaushot_spatial_distances.txt",
    np.column_stack((
        stripe_rows,
        position_kpc,
        radius_kpc,
        np.full(nstripes, position_error_kpc),
        rotation_good
    )),
    header="original_row signed_position_kpc radius_kpc position_error_kpc accepted",
    fmt=["%d", "%.6f", "%.6f", "%.6f", "%d"]
)

plt.figure(figsize=(9, 5))
plt.errorbar(
    position_kpc[rotation_good],
    velocity[rotation_good],
    xerr=position_error_kpc,
    fmt="o",
    capsize=2
)
plt.axhline(0, color="gray", linewidth=0.7)
plt.axvline(0, color="gray", linestyle="--")
plt.xlabel("projected position relative to center (kpc)")
plt.ylabel("line-of-sight velocity (km/s)")
plt.title("Galaxy rotation curve in physical units")
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_velocity_kpc.png",
    dpi=200
)
plt.close()

# step 21 plot the radius of each accepted spectrum
plt.figure(figsize=(9, 5))

plt.errorbar(
    stripe_rows[rotation_good],
    radius_kpc[rotation_good],
    yerr=position_error_kpc,
    fmt="o",
    capsize=3
)

plt.axvline(
    center_row,
    color="gray",
    linestyle="--",
    label="galaxy center"
)

plt.xlabel("original row at spectrum center")
plt.ylabel("projected radius (kpc)")
plt.title("Projected radius of each accepted spectrum")
plt.legend()
plt.tight_layout()

plt.savefig(
    outdir / "project_reeselaushot_radius_uncertainties.png",
    dpi=200
)
plt.close()

# step 22 estimate enclosed mass using the measured line-of-sight speeds
gravity = 4.30091e-6  # kpc (km/s)^2 per solar mass

mass_good = rotation_good & (radius_kpc > 0)

mass_radius = radius_kpc[mass_good]
mass_velocity = velocity[mass_good]

enclosed_mass = mass_velocity**2 * mass_radius / gravity

print("\nStep 22: provisional enclosed mass")
print("Masses use line-of-sight velocities without inclination correction")

for side, selection in (
    ("negative-position side", position_kpc[mass_good] < 0),
    ("positive-position side", position_kpc[mass_good] > 0)
):
    side_indices = np.flatnonzero(selection)
    outer_index = side_indices[
        np.argmax(mass_radius[side_indices])
    ]

    print(side)
    print("Outermost radius:", mass_radius[outer_index], "kpc")
    print("Velocity:", mass_velocity[outer_index], "km/s")
    print("Enclosed mass:", enclosed_mass[outer_index], "solar masses")

np.savetxt(
    outdir / "project_reeselaushot_enclosed_mass.txt",
    np.column_stack((
        stripe_rows[mass_good],
        position_kpc[mass_good],
        mass_radius,
        mass_velocity,
        enclosed_mass
    )),
    header="original_row position_kpc radius_kpc velocity_km_s provisional_mass_Msun",
    fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6e"]
)

plt.figure(figsize=(9, 5))

for label, selection in (
    ("negative-position side", position_kpc[mass_good] < 0),
    ("positive-position side", position_kpc[mass_good] > 0)
):
    plt.plot(
        mass_radius[selection],
        enclosed_mass[selection] / 1e11,
        "o",
        label=label
    )

plt.xlabel("projected radius (kpc)")
plt.ylabel("provisional enclosed mass (10¹¹ solar masses)")
plt.title("Dynamical mass estimate without inclination correction")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_enclosed_mass.png",
    dpi=200
)
plt.close()

# step 23 propagate velocity and position errors into the mass estimate
velocity_error = velocity_scatter
radius_error = position_error_kpc

mass_error = np.sqrt(
    (
        2 * mass_velocity * mass_radius
        * velocity_error / gravity
    )**2
    + (
        mass_velocity**2 * radius_error / gravity
    )**2
)

print("\nStep 23: provisional mass uncertainties")
print("Adopted velocity scatter:", velocity_error, "km/s")
print("Adopted radius uncertainty:", radius_error, "kpc")
print("Distance and inclination uncertainties are not included")

for side, selection in (
    ("negative-position side", position_kpc[mass_good] < 0),
    ("positive-position side", position_kpc[mass_good] > 0)
):
    side_indices = np.flatnonzero(selection)
    outer_index = side_indices[
        np.argmax(mass_radius[side_indices])
    ]

    print(side)
    print(
        "Outermost enclosed mass:",
        enclosed_mass[outer_index],
        "+/-",
        mass_error[outer_index],
        "solar masses"
    )

np.savetxt(
    outdir / "project_reeselaushot_mass_uncertainties.txt",
    np.column_stack((
        stripe_rows[mass_good],
        mass_radius,
        mass_velocity,
        enclosed_mass,
        mass_error
    )),
    header="original_row radius_kpc velocity_km_s mass_Msun provisional_error_Msun",
    fmt=["%d", "%.6f", "%.6f", "%.6e", "%.6e"]
)

plt.figure(figsize=(9, 5))

for label, selection in (
    ("negative-position side", position_kpc[mass_good] < 0),
    ("positive-position side", position_kpc[mass_good] > 0)
):
    plt.errorbar(
        mass_radius[selection],
        enclosed_mass[selection] / 1e11,
        xerr=radius_error,
        yerr=mass_error[selection] / 1e11,
        fmt="o",
        capsize=2,
        label=label
    )

plt.xlabel("projected radius (kpc)")
plt.ylabel("enclosed dynamical mass (10¹¹ solar masses)")
plt.title("Enclosed dynamical mass with conditional uncertainties")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_mass_uncertainties.png",
    dpi=200
)
plt.close()

# step 24 compare outer speeds with a constant-enclosed-mass prediction
outer_radius = 15.0  # kpc, a provisional outer-region boundary

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

print("\nStep 24: outer rotation comparison")
print("Outer-region boundary:", outer_radius, "kpc")

for ax, label, selection in zip(
    axes,
    ("negative-position side", "positive-position side"),
    (
        position_kpc[mass_good] < 0,
        position_kpc[mass_good] > 0
    )
):
    radii = mass_radius[selection]
    speeds = np.abs(mass_velocity[selection])

    order = np.argsort(radii)
    radii = radii[order]
    speeds = speeds[order]

    outer = radii >= outer_radius
    outer_radii = radii[outer]
    outer_speeds = speeds[outer]

    anchor_radius = outer_radii[0]
    anchor_speed = outer_speeds[0]

    curve_radius = np.linspace(
        anchor_radius, outer_radii[-1], 200
    )
    kepler_speed = anchor_speed * np.sqrt(
        anchor_radius / curve_radius
    )

    predicted_outer_speed = anchor_speed * np.sqrt(
        anchor_radius / outer_radii[-1]
    )

    print(label)
    print("Number of outer points:", len(outer_radii))
    print("Anchor radius:", anchor_radius, "kpc")
    print("Anchor speed:", anchor_speed, "km/s")
    print("Outermost measured speed:", outer_speeds[-1], "km/s")
    print(
        "Constant-mass predicted outer speed:",
        predicted_outer_speed,
        "km/s"
    )

    ax.errorbar(
        radii, speeds,
        yerr=velocity_error,
        fmt="o",
        capsize=2,
        label="measured speed"
    )
    ax.plot(
        curve_radius, kepler_speed, "--",
        label="constant enclosed mass"
    )
    ax.axvline(outer_radius, color="gray", linestyle=":")
    ax.set_xlabel("projected radius (kpc)")
    ax.set_title(label)
    ax.legend()

axes[0].set_ylabel("absolute line-of-sight speed (km/s)")
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_outer_rotation.png",
    dpi=200
)
plt.close()

# check whether the residual pattern depends on polynomial degree
degrees = [3, 4, 5]
model_results = []

fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

print("\nVelocity model comparison")
print("degree   residual scatter   prediction RMS (km/s)")

for degree, ax in zip(degrees, axes):
    coefficients = np.polyfit(
        fit_positions, fit_velocities, degree
    )

    predicted = np.polyval(coefficients, fit_positions)
    residuals = fit_velocities - predicted

    scatter = np.sqrt(
        np.sum(residuals**2)
        / (len(fit_velocities) - degree - 1)
    )

    # predict each point using a fit that leaves that point out
    prediction_errors = np.zeros(len(fit_velocities))

    for index in range(len(fit_velocities)):
        keep = np.arange(len(fit_velocities)) != index

        trial_coefficients = np.polyfit(
            fit_positions[keep],
            fit_velocities[keep],
            degree
        )

        prediction_errors[index] = (
            fit_velocities[index]
            - np.polyval(trial_coefficients, fit_positions[index])
        )

    prediction_rms = np.sqrt(np.mean(prediction_errors**2))
    model_results.append([degree, scatter, prediction_rms])

    print(f"{degree:6d}  {scatter:17.4f}  {prediction_rms:14.4f}")

    ax.plot(fit_positions, residuals, "o")
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.set_ylabel("residual (km/s)")
    ax.set_title(f"Degree {degree}")

axes[-1].set_xlabel("y offset from center (original pixels)")
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_velocity_model_check.png",
    dpi=200
)
plt.close()

np.savetxt(
    outdir / "project_reeselaushot_velocity_model_check.txt",
    model_results,
    header="degree residual_scatter_km_s leave_one_out_prediction_RMS_km_s",
    fmt=["%d", "%.6f", "%.6f"]
)

# step 24 inspect a candidate continuum window before measuring galaxy light
continuum_columns = (pixels >= 180) & (pixels <= 240)

fig, axes = plt.subplots(2, 1, figsize=(10, 7))

axes[0].plot(
    pixels[valid_columns],
    galaxy_sky_final[reference_row, valid_columns],
    linewidth=0.8
)
axes[0].axvspan(
    180, 240, color="orange", alpha=0.3,
    label="candidate continuum window"
)
axes[0].set_xlabel("x pixel")
axes[0].set_ylabel("sky-subtracted value")
axes[0].set_title("Central galaxy spectrum")
axes[0].legend()

for target_row in (64, 104, 139, 174, 219, 249):
    index = np.argmin(np.abs(stripe_rows - target_row))

    axes[1].plot(
        pixels[continuum_columns],
        galaxy_sky_final[index, continuum_columns],
        linewidth=0.8,
        label=f"row {stripe_rows[index]}"
    )

axes[1].set_xlabel("x pixel")
axes[1].set_ylabel("sky-subtracted value")
axes[1].set_title("Candidate continuum window at different slit positions")
axes[1].legend(ncol=2)

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_continuum_window_check.png",
    dpi=200
)
plt.close()

# step 24 measure continuum brightness along the slit
continuum = np.median(
    galaxy_sky_final[:, continuum_columns],
    axis=1
)

# compare two halves of the window as a consistency check
left_columns = (pixels >= 180) & (pixels <= 209)
right_columns = (pixels >= 210) & (pixels <= 240)

continuum_left = np.median(
    galaxy_sky_final[:, left_columns], axis=1
)
continuum_right = np.median(
    galaxy_sky_final[:, right_columns], axis=1
)

print("\nStep 24: continuum brightness profile")
print("Values are relative detector counts, not calibrated luminosities")
print("original row   radius kpc   continuum   left half   right half")

for index in np.flatnonzero(rotation_good):
    print(
        f"{stripe_rows[index]:12d}  "
        f"{radius_kpc[index]:10.3f}  "
        f"{continuum[index]:10.4f}  "
        f"{continuum_left[index]:10.4f}  "
        f"{continuum_right[index]:10.4f}"
    )

np.savetxt(
    outdir / "project_reeselaushot_continuum_profile.txt",
    np.column_stack((
        stripe_rows,
        position_kpc,
        continuum,
        continuum_left,
        continuum_right,
        rotation_good
    )),
    header="original_row position_kpc continuum left_half right_half accepted",
    fmt=["%d", "%.6f", "%.6f", "%.6f", "%.6f", "%d"]
)

fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

axes[0].plot(position_kpc, continuum, "o-", label="full window")
axes[0].plot(position_kpc, continuum_left, "--", label="left half")
axes[0].plot(position_kpc, continuum_right, ":", label="right half")
axes[0].axhline(0, color="gray", linewidth=0.7)
axes[0].set_ylabel("relative continuum brightness")
axes[0].set_title("Galaxy light and rotation along the slit")
axes[0].legend()

axes[1].errorbar(
    position_kpc[rotation_good],
    np.abs(velocity[rotation_good]),
    yerr=velocity_error,
    fmt="o",
    capsize=2
)
axes[1].set_xlabel("projected position relative to center (kpc)")
axes[1].set_ylabel("absolute line-of-sight speed (km/s)")

plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_light_and_rotation.png",
    dpi=200
)
plt.close()

# step 24 compare enclosed mass with cumulative light inside the slit
comparison_radii = np.unique(radius_kpc[rotation_good])
slit_light = np.zeros(len(comparison_radii))

for index, radius in enumerate(comparison_radii):
    inside = radius_kpc <= radius + 1e-8

    # retain negative sky-subtracted values to avoid biasing the sum upward
    slit_light[index] = np.sum(continuum[inside]) * stripe_height

anchor_index = np.argmin(np.abs(comparison_radii - 15))
anchor_light = slit_light[anchor_index]

print("\nStep 24: cumulative slit-light comparison")
print("Normalization radius:", comparison_radii[anchor_index], "kpc")
print("Slit light is not the total galaxy luminosity")

plt.figure(figsize=(9, 5))
plt.plot(
    comparison_radii,
    slit_light / anchor_light,
    "k-",
    label="cumulative slit light"
)

for label, selection in (
    ("negative-position mass", position_kpc[mass_good] < 0),
    ("positive-position mass", position_kpc[mass_good] > 0)
):
    side_radius = mass_radius[selection]
    side_mass = enclosed_mass[selection]

    order = np.argsort(side_radius)
    side_radius = side_radius[order]
    side_mass = side_mass[order]

    anchor = np.argmin(
        np.abs(side_radius - comparison_radii[anchor_index])
    )

    mass_growth = side_mass / side_mass[anchor]

    plt.plot(
        side_radius,
        mass_growth,
        "o",
        label=label
    )

    outer_light = np.interp(
        side_radius[-1], comparison_radii, slit_light
    ) / anchor_light

    print(label)
    print("Outermost radius:", side_radius[-1], "kpc")
    print("Mass growth factor:", mass_growth[-1])
    print("Cumulative slit-light growth factor:", outer_light)
    print("Relative mass/slit-light growth:", mass_growth[-1] / outer_light)

plt.axhline(1, color="gray", linestyle=":")
plt.xlabel("projected radius (kpc)")
plt.ylabel("growth relative to the normalization radius")
plt.title("Enclosed mass and cumulative slit-light growth")
plt.legend()
plt.tight_layout()
plt.savefig(
    outdir / "project_reeselaushot_mass_light_growth.png",
    dpi=200
)
plt.close()

np.savetxt(
    outdir / "project_reeselaushot_cumulative_slit_light.txt",
    np.column_stack((comparison_radii, slit_light)),
    header="radius_kpc cumulative_relative_slit_light",
    fmt="%.6f"
)

# step 24 test small constant offsets in the continuum background
background_offsets = [-1.0, 0.0, 1.0]
normalization_radius = comparison_radii[anchor_index]
sensitivity_results = []

print("\nStep 24: background sensitivity")
print("Offsets are trial values, not measured uncertainty limits")
print("side   offset   mass growth   slit-light growth   relative growth")

for side, selection in (
    (-1, position_kpc[mass_good] < 0),
    (1, position_kpc[mass_good] > 0)
):
    radii = mass_radius[selection]
    masses = enclosed_mass[selection]

    order = np.argsort(radii)
    radii = radii[order]
    masses = masses[order]

    anchor = np.argmin(np.abs(radii - normalization_radius))
    mass_growth = masses[-1] / masses[anchor]

    inside_anchor = radius_kpc <= normalization_radius + 1e-8
    inside_outer = radius_kpc <= radii[-1] + 1e-8

    for offset in background_offsets:
        trial_continuum = continuum + offset

        light_growth = (
            np.sum(trial_continuum[inside_outer])
            / np.sum(trial_continuum[inside_anchor])
        )

        relative_growth = mass_growth / light_growth

        sensitivity_results.append([
            side, offset, radii[anchor], radii[-1],
            mass_growth, light_growth, relative_growth
        ])

        print(
            f"{side:4d}  {offset:7.1f}  "
            f"{mass_growth:11.4f}  {light_growth:17.4f}  "
            f"{relative_growth:15.4f}"
        )

np.savetxt(
    outdir / "project_reeselaushot_background_sensitivity.txt",
    sensitivity_results,
    header="side trial_offset anchor_kpc outer_kpc mass_growth slit_light_growth relative_growth",
    fmt="%.6f"
)

# step 24 compare the outermost speed with the constant-mass prediction
# These uncertainties assume independent velocity and position errors.
# The residual scatter is an uncertainty estimate, not a measured noise model.

print("\nStep 24: uncertainty-aware outer rotation comparison")
print("Conditional on independent errors and the adopted residual scatter")

comparison_results = []

for side in (-1, 1):
    selection = (
        mass_good
        & (position_kpc * side > 0)
        & (radius_kpc >= outer_radius)
    )

    radii = radius_kpc[selection]
    speeds = np.abs(velocity[selection])

    order = np.argsort(radii)
    radii = radii[order]
    speeds = speeds[order]

    r_anchor = radii[0]
    r_outer = radii[-1]
    v_anchor = speeds[0]
    v_outer = speeds[-1]

    predicted_speed = v_anchor * np.sqrt(r_anchor / r_outer)

    # Propagate both the anchor velocity and the two radii.
    prediction_error = np.sqrt(
        (np.sqrt(r_anchor / r_outer) * velocity_error)**2
        + (predicted_speed * radius_error / (2 * r_anchor))**2
        + (predicted_speed * radius_error / (2 * r_outer))**2
    )

    difference = v_outer - predicted_speed
    difference_error = np.sqrt(
        velocity_error**2 + prediction_error**2
    )

    standardized_difference = difference / difference_error

    print("\nSide:", side)
    print("Anchor radius:", r_anchor, "kpc")
    print("Outermost radius:", r_outer, "kpc")
    print("Measured outer speed:", v_outer, "+/-",
          velocity_error, "km/s")
    print("Constant-mass prediction:", predicted_speed, "+/-",
          prediction_error, "km/s")
    print("Measured minus predicted:", difference, "+/-",
          difference_error, "km/s")
    print("Difference / adopted uncertainty:",
          standardized_difference)

    comparison_results.append([
        side, r_anchor, r_outer, v_outer, predicted_speed,
        prediction_error, difference, difference_error,
        standardized_difference
    ])

np.savetxt(
    outdir / "project_reeselaushot_outer_rotation_uncertainty.txt",
    comparison_results,
    header=(
        "side anchor_kpc outer_kpc measured_kms predicted_kms "
        "prediction_error_kms difference_kms difference_error_kms "
        "standardized_difference"
    ),
    fmt="%.6f"
)
