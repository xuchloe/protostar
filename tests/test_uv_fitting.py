import pytest
import numpy as np
from uv_fit import uv_fit_no_image
from casatools import componentlist, table
from casatasks import simobserve, uvmodelfit, mstransform
from astropy.coordinates import SkyCoord, Angle
import astropy.units as units
from pathlib import Path
import os
import re
import shutil

def generate_averaged_ms(
    project_name: str,
    source_position: str,
    source_type : str,
    flux: float,
    major_axis: str | None = None,
    ratio: float | None = None,
    position_angle: str | None = None,
    flux_unit: str = 'Jy',
    field_center: str = 'J2000 18h00m00.0s -23d00m00.0s',
    antenna_list: str | Path = 'alma;0.5arcsec',
    freq: float = 230.0,
    freq_unit: str = 'GHz',
    compwidth: str | int | float = '2.0GHz',
    comp_nchan: int = 64,
    totaltime: str | int | float = '1200s',
    integration: str | int | float = '200s',
):
    """
    Generate a synthetic CASA Measurement Set with `simobserve()` and average
    over spectral windows and channels with `mstransform()`.

    Parameters
    ----------
    project_name : str
        The name of the simulated project.
    source_position : str
        The position of the source, in the format '[Frame] [RA] [Dec]', with
        the following styles accepted:
        '[Frame] HHhMMmSS.Ss +/-DDdMMmSS.Ss'
        '[Frame] HH:MM:SS.S +/-DD:MM:SS.S'
        '[Frame] DDD.DDdeg +/-DD.DDdeg'.
        Valid reference frames are J2000, B1950, and GALACTIC.
    source_type: str
        The type/shape of the source.
        The accepted values (case-sensitive) are 'point', 'Gaussian', and
        'disk'.
    flux : float
        The flux of the source, in units of `flux_unit`.
    major_axis : str | None, optional
        The major axis of the source, if the source is extended.
        The accepted format is a numerical value directly followed by a valid
        angular unit: 'arcsec' (arcseconds), 'arcmin' (arcminutes), 'deg'
        (degrees), 'rad' (radians).
    ratio : float | None, optional
        The ratio of the minor axis to the major axis of the source, if the
        source is extended.
    position_angle: str | None, optional
        The position angle of the source, if the source is not rotationally
        symmetric.
        The accepted format is a numerical value directly followed by a valid
        angular unit: 'deg' (degrees), 'rad' (radians).
    flux_unit: str, optional
        The unit of the source's flux.
        Accepted values are 'Jy' (Jansky), 'mJy' (milli-Jansky), 'uJy'
        (micro-Jansky), 'K' (Kelvin).
    field_center: str, optional
        The position of the field center, in the format '[Frame] [RA] [Dec]',
        with the following styles accepted:
        '[Frame] HHhMMmSS.Ss +/-DDdMMmSS.Ss'
        '[Frame] HH:MM:SS.S +/-DD:MM:SS.S'
        '[Frame] DDD.DDdeg +/-DD.DDdeg'.
        Valid reference frames are J2000, B1950, and GALACTIC.
    antenna_list : str | Path
        A string-parsable antenna list or a path to the antenna configuration
        file.
    freq : float, optional
        The central sky frequency of the simulated observation track, in the
        units given by `freq_unit`.
    freq_unit : str, optional
        The frequency unit. Accepted values are 'GHz' (Gigahertz), 'MHz'
        (Megahertz), 'kHz' (Kilohertz), 'Hz' (Hertz).
    compwidth : str | int | float, optional
        The total, continuous bandwidth of the spectral window of the simulated
        observation track.
        The accepted format is a numerical value directly followed by a valid
        frequency unit: 'GHz' (Gigahertz), 'MHz' (Megahertz), 'kHz'
        (Kilohertz), 'Hz' (Hertz).
        Pure numbers are assumed to be in Hz.
    comp_nchan : int, optional
        The number of discrete spectral frequency channels inside the total
        bandwidth of the simulated observation track.
    totaltime : str | int | float, optional
        The total duration of the simulated obesrvation track.
        The accepted format is a numerical value directly followed by a valid
        time unit: 's' (seconds), 'min' (minutes), 'h' (hours), 'd' (days).
        Pure numbers are assumed to be in seconds.
    integration : str, optional
        The integration interval of a single simulated visibility measurement
        stamp.
        The accepted format is a numerical value directly followed by a valid
        time unit: 's' (seconds), 'min' (minutes), 'h' (hours), 'd' (days).
        Pure numbers are assumed to be in seconds.

    Notes
    -----
    The default values are set to match ALMA Band 6 parameters.
    """
    cl_name = str(Path(__file__).resolve().parent / f"{project_name}.cl")

    cl = componentlist()

    repo_dir = Path(__file__).resolve().parent.parent
    tests_dir = repo_dir / "tests"
    project_dir = tests_dir / project_name
    cl_name = tests_dir / f"{project_name}.cl"

    # Remove previous outputs.
    if project_dir.exists():
        shutil.rmtree(project_dir)

    if cl_name.exists():
        shutil.rmtree(cl_name) if cl_name.is_dir() else cl_name.unlink()

    if major_axis:
        parsed_maj_ax = re.match(r'^(\d+\.?\d*)([a-zA-Z]+)', major_axis)
    if ratio:
        min_ax_val = float(parsed_maj_ax.group(1)) * ratio
        minor_axis = f'{min_ax_val}' + parsed_maj_ax.group(2)

    source_params = {
        'flux': flux,
        'fluxunit': flux_unit,
        'shape': source_type,
        'dir': source_position,
    }
    if source_type in ['Gaussian', 'disk']:
        source_params['majoraxis'] = major_axis
        source_params['minoraxis'] = minor_axis
        source_params['positionangle'] = position_angle

    cl.addcomponent(**source_params)

    # Save components to disk.
    cl.rename(str(cl_name))
    for i in range(cl.length()):
        cl.setspectrum(
            which=i,
            type='constant',
            index=0.0,
        )
        cl.setfreq(which=i, value=freq, unit=freq_unit)
    cl.done()

    old_cwd = Path.cwd()

    try:
        os.chdir(tests_dir)

        simobserve(
            project=project_name,  # Just "plc", NOT "tests/plc"
            complist=str(cl_name),
            compwidth=compwidth,
            comp_nchan=comp_nchan,
            obsmode='int',
            antennalist=antenna_list,
            totaltime=totaltime,
            integration=integration,
            direction=field_center,
            thermalnoise='tsys-atm',
            graphics='none',
            verbose=True,
            overwrite=True,
        )
    finally:
        os.chdir(old_cwd)

    vis = project_dir / f'{project_name}.alma_0.5arcsec.ms'
    outputvis = project_dir / f'{project_name}_averaged.alma_0.5arcsec.ms'

    # Get the number of channels in each spectral window and total number of
    # channels across SPWs.
    tb = table()
    tb.open(str(vis) + '/SPECTRAL_WINDOW')
    nchan_per_spw = tb.getcol('NUM_CHAN')
    tb.close()
    total_nchan = int(nchan_per_spw.sum())

    # Average all channels into one output channel.
    mstransform(
        vis=str(vis),
        outputvis=str(outputvis),
        datacolumn='all',
        combinespws=False,  # Because there is only 1 SPW.
        chanaverage=True,
        chanbin=total_nchan,
        keepflags=False,
    )


def ms_uv_fit_no_image(
    ms_path : str | Path,
    source_type : str,
    flux_guess : float,
    ra_guess : float,
    dec_guess : float,
    width_guess : float | None = None,
    ratio_guess : float | None = None,
    pa_guess : float | None = None,
    niter : int = 5,
):
    casa_src_type = source_type.upper()
    uv_fit_src_type = source_type.lower()

    if casa_src_type not in ['P', 'G', 'D']:
        raise ValueError(
            "The source type 'source_type' must be one of 'P', 'p', 'G', 'g', "
            f"'D', or 'd'. Got {source_type}."
        )

    sourcepar = [
        flux_guess,
        ra_guess,
        dec_guess,
    ]

    if casa_src_type in ['G', 'D']:
        sourcepar += [
            width_guess,
            ratio_guess,
            pa_guess
        ]

    fit_cl = os.path.join(os.path.dirname(ms_path), 'fit.cl')

    uvmodelfit(
        vis=ms_path,
        field="",
        spw="",
        comptype=casa_src_type,
        sourcepar=sourcepar,
        niter=niter,
        outfile=fit_cl,
    )

    cl = componentlist()
    cl.open(fit_cl)

    fit = cl.getcomponent(0)

    uvmf_results = {}

    uvmf_results['flux'] = fit['flux']['value'][0]

    fit_ra = fit['shape']['direction']['m0']['value']
    fit_dec = fit['shape']['direction']['m1']['value']

    field_center = '18h00m00.0s -23d00m00.0s'
    coord_ref = SkyCoord(field_center, frame='fk5')

    ra_ref = coord_ref.ra.rad
    dec_ref = coord_ref.dec.rad

    dra = Angle(fit_ra - ra_ref, units.radian).wrap_at(180 * units.deg)

    uvmf_results['ra'] = (
        dra * np.cos(dec_ref)
    ).to(units.arcsec).value

    uvmf_results['dec'] = Angle(
        fit_dec - dec_ref, units.radian
    ).to(units.arcsec).value

    if casa_src_type in ['G', 'D']:
        uvmf_results['major_axis'] = Angle(
            fit['shape']['majoraxis']['value'], units.arcmin
        ).to(units.arcsec).value
        uvmf_results['minor_axis'] = Angle(
            fit['shape']['minoraxis']['value'], units.arcmin
        ).to(units.arcsec).value
        uvmf_results['theta'] = fit['shape']['positionangle']['value']

    cl.close()
    cl.done()

    tb = table()
    tb.open(ms_path)

    try:
        uvw_meters = tb.getcol("UVW").T
        vis = tb.getcol('DATA').transpose(2, 0, 1)
        weights = tb.getcol("WEIGHT").T
    finally:
        tb.close()

    # Read observing frequencies.
    tb.open(ms_path + "/SPECTRAL_WINDOW")
    freqs = tb.getcol("CHAN_FREQ")  # Hz
    tb.close()
    freq_hz = freqs[0, 0]  # Since channels should all be averaged into one.

    # Convert UVW into wavelengths.
    c = 299792458.0
    uvw_lambda = uvw_meters * (freq_hz / c)

    # Antenna diameter.
    tb.open(ms_path + "/ANTENNA")
    diameters = tb.getcol("DISH_DIAMETER")  # Meters
    tb.close()
    D = np.mean(diameters)

    # Perform a geometric average of the parallel hand polarizations.
    v1 = np.array(vis[:, 0, 0])
    v2 = np.array(vis[:, 1, 0])
    w1 = np.array(weights[:, 0])
    w2 = np.array(weights[:, 1])

    total_weight = w1 + w2
    averaged_vis = (w1 * v1 + w2 * v2) / total_weight

    c = 299792458.0

    u = uvw_lambda[:, 0]
    v = uvw_lambda[:, 1]
    re = averaged_vis.real
    im = averaged_vis.imag
    freq_holder = [freq_hz] * len(u)

    vis = []
    temp_vis = zip(freq_holder, u, v, re, im, total_weight)
    for tup in temp_vis:
        vis.append(list(tup))

    uv_fit_results = uv_fit_no_image(
        vis=vis,
        sources=[f'{uv_fit_src_type}'],
        flux_guess=[flux_guess],
        ra_guess=[ra_guess],
        dec_guess=[dec_guess],
        width_guess=[width_guess],
        ratio_guess=[ratio_guess],
        angle_guess=[pa_guess],
        antenna_diameter=D,
        extreme_case_check=False,
    )

    return (uvmf_results, uv_fit_results)

##### POINT SOURCE TESTING #####
@pytest.mark.parametrize(
    "project_name, source_position, flux, ra, dec",
    [
        pytest.param(
            'phc',
            'J2000 18h00m00.0s -23d00m00.0s',
            1,
            0,
            0,
            id='point_highflux_centered'
        ),
        pytest.param(
            'plc',
            'J2000 18h00m00.0s -23d00m00.0s',
            0.06,
            0,
            0,
            id='point_lowflux_centered'
        ),
        pytest.param(
            'pho',
            'J2000 18h00m00.217s -23d00m01.0s',
            1,
            3,
            -1,
            id='point_highflux_offset'
        ),
        pytest.param(
            'plc',
            'J2000 18h00m00.217s -23d00m01.0s',
            0.06,
            3,
            -1,
            id='point_lowflux_offset'
        ),
    ],
)


def test_uv_point(
    project_name: str,
    source_position: str,
    flux: float,
    ra: float,
    dec: float,
):
    generate_averaged_ms(
        project_name=project_name,
        source_position=source_position,
        source_type='point',
        flux=flux,
    )
    both_results = ms_uv_fit_no_image(
        ms_path=str(Path(__file__).resolve().parent / f'{project_name}/{project_name}_averaged.alma_0.5arcsec.ms'),
        source_type='P',
        flux_guess=flux,
        ra_guess=ra,
        dec_guess=dec,
    )
    uvmf_results = both_results[0]
    uv_fit_results = both_results[1][0]['result']['source_1']

    flux_result, flux_uncert = uv_fit_results['flux'][0]
    ra_result, ra_uncert = uv_fit_results['ra'][0]
    dec_result, dec_uncert = uv_fit_results['dec'][0]

    uvmf_flux = uvmf_results['flux']
    uvmf_ra = uvmf_results['ra']
    uvmf_dec = uvmf_results['dec']

    assert abs(uvmf_flux - flux_result) <= flux_uncert
    assert abs(uvmf_ra - ra_result) <= ra_uncert
    assert abs(uvmf_dec - dec_result) <= dec_uncert


##### EXTENDED SOURCE TESTING #####
@pytest.mark.parametrize(
    "project_name, source_position, flux, ra, dec, major_axis, ratio, position_angle, source_type",
    [
        pytest.param(
            'gsmho',
            'J2000 18h00m00.217s -23d00m01.0s',
            1,
            3,
            -1,
            '1.0arcsec',
            0.7,
            '20deg',
            'Gaussian',
            id='gaussian_small_moderateratio_highflux_offset',
        ),
        pytest.param(
            'dsmho',
            'J2000 18h00m00.217s -23d00m01.0s',
            1,
            3,
            -1,
            '1.0arcsec',
            0.7,
            '20deg',
            'disk',
            id='disk_small_moderateratio_highflux_offset'
        ),
    ],
)


def test_uv_extended(
    project_name: str,
    source_position: str,
    flux: float,
    ra: float,
    dec: float,
    major_axis: str,
    ratio: float,
    position_angle: str,
    source_type: str
):
    if source_type not in ['Gaussian', 'disk']:
        raise ValueError(
            'source_type must be either "Gaussian" or "disk", '
            f'got {source_type}.'
        )
    generate_averaged_ms(
        project_name=project_name,
        source_position=source_position,
        source_type=source_type,
        flux=flux,
        major_axis=major_axis,
        ratio=ratio,
        position_angle=position_angle,
    )
    majax_match = re.search(r'\d+(?:\.\d+)?', major_axis)
    majax_number = float(majax_match.group()) if majax_match else ""
    if isinstance(majax_number, str):
        raise ValueError(
            f"Could not parse a number from major_axis ({major_axis})."
        )
    pa_match = re.search(r'\d+(?:\.\d+)?', position_angle)
    pa_number = float(pa_match.group()) if pa_match else ""
    if isinstance(pa_number, str):
        raise ValueError(
            f"Could not parse a number from position_angle ({position_angle})."
        )

    both_results = ms_uv_fit_no_image(
        ms_path=str(Path(__file__).resolve().parent / f'{project_name}/{project_name}_averaged.alma_0.5arcsec.ms'),
        source_type=source_type[0],
        flux_guess=flux,
        ra_guess=ra,
        dec_guess=dec,
        width_guess=majax_number,
        ratio_guess=ratio,
        pa_guess=pa_number,
    )
    uvmf_results = both_results[0]
    uv_fit_results = both_results[1][0]['result']['source_1']

    flux_result, flux_uncert = uv_fit_results['flux'][0]
    ra_result, ra_uncert = uv_fit_results['ra'][0]
    dec_result, dec_uncert = uv_fit_results['dec'][0]
    majax_result, majax_uncert = uv_fit_results['major_axis'][0]
    minax_result, minax_uncert = uv_fit_results['minor_axis'][0]
    pa_result, pa_uncert = uv_fit_results['theta'][0]

    uvmf_flux = uvmf_results['flux']
    uvmf_ra = uvmf_results['ra']
    uvmf_dec = uvmf_results['dec']
    uvmf_majax = uvmf_results['major_axis']
    uvmf_minax = uvmf_results['minor_axis']
    uvmf_pa = uvmf_results['theta']

    assert abs(uvmf_flux - flux_result) <= flux_uncert
    assert abs(uvmf_ra - ra_result) <= ra_uncert
    assert abs(uvmf_dec - dec_result) <= dec_uncert
    assert abs(uvmf_majax - majax_result) <= majax_uncert
    assert abs(uvmf_minax - minax_result) <= minax_uncert
    assert abs(uvmf_pa - pa_result) <= pa_uncert
