#!/usr/bin/env python3
"""Offline regression check for sky-position-angle / phase orientation."""

import datetime as dt
import numpy as np

import planetary_renderer as pr


def _venus_fixture(pa_deg: float = 295.0, phase_deg: float = 115.0):
    spec = next(p for p in pr.PLANETS if p.name == "Venus")
    return spec, pr.PlanetEphemeris(
        name="Venus",
        horizons_id=spec.horizons_id,
        epoch_utc="2026-Aug-31 00:00:00",
        magnitude_v=-4.6,
        illuminated_percent=29.0,
        angular_diameter_arcsec=34.0,
        observer_sub_lon_deg=0.0,
        observer_sub_lat_deg=0.0,
        solar_sub_lon_deg=0.0,
        solar_sub_lat_deg=0.0,
        subsolar_pa_deg=pa_deg,
        subsolar_distance_arcsec=0.0,
        north_pole_pa_deg=5.0,
        north_pole_distance_arcsec=0.0,
        phase_angle_deg=phase_deg,
        equatorial_radius_km=spec.fallback_r_eq_km,
        polar_radius_km=spec.fallback_r_pol_km,
        source_url="offline fixture",
        raw_header=[],
        raw_row=[],
    )


def main():
    # In north-up, west-right presentation, east (PA=90) is screen-left.
    x90, y90 = pr._horizons_pa_screen_components(90.0)
    x270, y270 = pr._horizons_pa_screen_components(270.0)
    assert x90 < -0.999 and abs(y90) < 1e-9
    assert x270 > 0.999 and abs(y270) < 1e-9

    spec, eph = _venus_fixture()
    image, _ = pr.render_planet_scene(spec, eph, size_px=700, use_texture_maps=False)
    rgb = image[..., :3]
    alpha = image[..., 3]
    lum = rgb.mean(axis=2) * alpha
    mid = lum.shape[1] // 2
    left = lum[:, :mid].sum()
    right = lum[:, mid:].sum()
    assert right > left * 1.5, (left, right)
    print("orientation regression test: PASS")
    print(f"fixture brightness right/left = {right/left:.3f}")


if __name__ == "__main__":
    main()
