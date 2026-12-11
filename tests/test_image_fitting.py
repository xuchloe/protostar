import pytest
from astropy.io import fits
import numpy as np
from find_source import summary
from casatasks import importfits, imfit
from pathlib import Path
import os


def test_imfit_summary():
    """
    Assert that image fitting with CASA's `imfit()` and with `summary()` return
    values that are within one standard error of their difference.

    Notes
    -----
    `imfit()` fits a Gaussian, while `summary()` fits a point source.
    """
    # Use a FITS file (downloaded from ALMA archives) in this tests folder.
    fits_file = Path(__file__).parent / 'uid___A002_X72d23d_X75f__HD37742_contB7.fits'

    # Get result from CASA's imfit().
    imagename = os.path.splitext(fits_file)[0] + ".image"
    user_imagename = os.path.expanduser(imagename)

    if not os.path.exists(user_imagename):
        importfits(
            fitsimage=fits_file,
            imagename=imagename,
            overwrite=False,
        )
    else:
        print(f"Using existing CASA image: {imagename}.")

    try:
        imfit_result = imfit(
            imagename=imagename,
            append=False,
            logfile='',
            complist='',
            overwrite=True,
        )
    finally:
        for log_file in Path("./").glob("casa-*.log"):
            log_file.unlink(missing_ok=True)

    # Only keep peak value (Jy), peak error (Jy), and coordinates relative to
    # field center (arcsec) for each source for the clean version.
    with fits.open(fits_file) as hdul:
        header_data = hdul[0].header
    cdelt1 = header_data['CDELT1']
    cdelt2 = header_data['CDELT2']
    axis1_sign = cdelt1 / abs(cdelt1)
    axis2_sign = cdelt2 / abs(cdelt2)
    naxis1 = header_data['NAXIS1']
    naxis2 = header_data['NAXIS2']
    center = ((naxis1 - 1) / 2, (naxis2 - 1) / 2)

    cleaned_imfit = {}
    for component_num, source in imfit_result['results'].items():
        pix_per_arcsec = imfit_result['pixelsperarcsec']
        if component_num != 'nelements':
            imfit_peak_val = source['peak']['value']
            imfit_peak_err = source['peak']['error']
            imfit_pixelcoords = source['pixelcoords']
            imfit_relative_pix = (
                float(
                    (imfit_pixelcoords[0] - center[0])
                    / pix_per_arcsec[0] * axis1_sign
                ),
                float(
                    (imfit_pixelcoords[1] - center[1])
                    / pix_per_arcsec[1] * axis2_sign
                ),
            )

            cleaned_imfit[component_num] = {
                'peak_value' : imfit_peak_val,
                'peak_error' : imfit_peak_err,
                'arcsec_coords' : imfit_relative_pix,
            }

    imfit_result = cleaned_imfit

    # Get result from summary().
    summary_result = summary(
        fits_file,
        plot=False,
    )

    # Only keep the information on the field center; internal and external peak
    # values (Jy) and coordinates relative to the field center (arcsec), and
    # their uncertainties.
    keys_to_keep = [
        'field_center',
        'int_peak_val',
        'int_peak_coord',
        'int_peak_uncert',
        'int_pos_uncert',
        'ext_peak_val',
        'ext_peak_coord',
        'ext_peak_uncert',
        'ext_pos_uncert',
    ]

    summary_result = {
        k: summary_result[k] for k in keys_to_keep
    }

    total_components = len(imfit_result)
    num_summary_int_peaks = len(summary_result['int_peak_val'])
    num_summary_ext_peaks = 0
    if isinstance(summary_result['ext_peak_val'], list):
        num_summary_ext_peaks = len(summary_result['ext_peak_val'])

    # Make sure that summary() detects at least as many sources as
    # imfit().
    assert num_summary_int_peaks + num_summary_ext_peaks >= total_components

    peak_diffs = []
    peak_errs = []
    ra_diffs = []
    ra_errs = []
    dec_diffs = []
    dec_errs = []
    for comp_num, source_info in imfit_result.items():
        number_only = int(comp_num.replace('component', ''))
        source_location = (
            'int' if number_only < num_summary_int_peaks
            else 'ext'
        )
        peak_key = f'{source_location}_peak_val'
        peak_uncert_key = f'{source_location}_peak_uncert'
        coord_key = f'{source_location}_peak_coord'
        pos_uncert_key = f'{source_location}_pos_uncert'
        peak_difference = abs(
            source_info['peak_value']
            - summary_result[peak_key][number_only]
        )
        peak_error = np.sqrt(
            source_info['peak_error']**2
            + summary_result[peak_uncert_key][number_only]**2
        )
        ra_difference, dec_difference = abs(
            np.array(source_info['arcsec_coords'])
            - np.array(summary_result[coord_key][number_only])
        )
        ra_error, dec_error = summary_result[pos_uncert_key][number_only]

        peak_diffs.append(peak_difference)
        peak_errs.append(peak_error)
        ra_diffs.append(ra_difference)
        ra_errs.append(ra_error)
        dec_diffs.append(dec_difference)
        dec_errs.append(dec_error)

    # All values within one standard error of their difference.
    assert np.all(peak_diffs <= np.array(peak_errs))
    assert np.all(ra_diffs <= np.array(ra_errs))
    assert np.all(dec_diffs <= np.array(dec_errs))
