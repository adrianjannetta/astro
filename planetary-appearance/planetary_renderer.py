#!/usr/bin/env python3
"""Planetary Appearance Renderer

Create a publication-friendly, geocentric graphic showing the apparent
planetary disks for a specified epoch, all at one common angular scale.

Ephemeris/physical-orientation quantities come from NASA/JPL Horizons.
The drawing itself is deterministic and generated locally with NumPy and
Matplotlib.

Geometry represented:
  * common apparent angular scale
  * equatorial angular diameter
  * illuminated phase and terminator position
  * apparent north-pole position angle
  * sub-observer latitude
  * oblate-spheroid projection (important for Jupiter/Saturn)
  * Saturn ring-plane projection and a simplified A/B/C-ring model
  * Saturn's globe shadow on the ring plane

Map-asset rendering is available for Mars, Jupiter and Saturn, and is used
by default. Those map assets live in the local assets folder and can be
replaced. Other planets use procedural textures. Geometric quantities and
displayed values are ephemeris-driven.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HORIZONS_ENDPOINT = "https://ssd.jpl.nasa.gov/api/horizons.api"
HORIZONS_QUANTITIES = "9,10,13,14,15,16,17,24"

MAP_ASSET_FILES: Dict[str, str] = {
    "Mars": "mars_map.png",
    "Jupiter": "jupiter_map.png",
    "Saturn": "saturn_map.png",
}
_TEXTURE_CACHE: Dict[str, Optional[np.ndarray]] = {}


@dataclass(frozen=True)
class PlanetSpec:
    name: str
    horizons_id: int
    fallback_r_eq_km: float
    fallback_r_pol_km: float
    base_rgb: Tuple[float, float, float]
    kind: str


PLANETS: Tuple[PlanetSpec, ...] = (
    PlanetSpec("Mercury", 199, 2439.7, 2439.7, (0.57, 0.55, 0.52), "mercury"),
    PlanetSpec("Venus",   299, 6051.8, 6051.8, (0.93, 0.83, 0.61), "venus"),
    PlanetSpec("Mars",    499, 3396.19, 3376.20, (0.76, 0.36, 0.20), "mars"),
    PlanetSpec("Jupiter", 599, 71492.0, 66854.0, (0.78, 0.68, 0.55), "jupiter"),
    PlanetSpec("Saturn",  699, 60268.0, 54364.0, (0.82, 0.74, 0.56), "saturn"),
    PlanetSpec("Uranus",  799, 25559.0, 24973.0, (0.56, 0.84, 0.88), "uranus"),
    PlanetSpec("Neptune", 899, 24764.0, 24341.0, (0.24, 0.42, 0.78), "neptune"),
)


@dataclass
class PlanetEphemeris:
    name: str
    horizons_id: int
    epoch_utc: str
    magnitude_v: float
    illuminated_percent: float
    angular_diameter_arcsec: float
    observer_sub_lon_deg: float
    observer_sub_lat_deg: float
    solar_sub_lon_deg: float
    solar_sub_lat_deg: float
    subsolar_pa_deg: float
    subsolar_distance_arcsec: float
    north_pole_pa_deg: float
    north_pole_distance_arcsec: float
    phase_angle_deg: float
    equatorial_radius_km: float
    polar_radius_km: float
    source_url: str
    raw_header: List[str]
    raw_row: List[str]

    @property
    def polar_ratio(self) -> float:
        return self.polar_radius_km / self.equatorial_radius_km


class HorizonsError(RuntimeError):
    pass


def _quoted(value: str) -> str:
    return f"'{value}'"


def build_horizons_url(spec: PlanetSpec, epoch: dt.datetime) -> str:
    epoch = epoch.astimezone(dt.timezone.utc)
    tlist = epoch.strftime("%Y-%b-%d %H:%M:%S")
    params = {
        "format": "text",
        "COMMAND": _quoted(str(spec.horizons_id)),
        "OBJ_DATA": _quoted("YES"),
        "MAKE_EPHEM": _quoted("YES"),
        "EPHEM_TYPE": _quoted("OBSERVER"),
        "CENTER": _quoted("500@399"),
        "TLIST": _quoted(tlist),
        "TLIST_TYPE": _quoted("CAL"),
        "TIME_TYPE": _quoted("UT"),
        "TIME_DIGITS": _quoted("SECONDS"),
        "QUANTITIES": _quoted(HORIZONS_QUANTITIES),
        "CSV_FORMAT": _quoted("YES"),
        "ANG_FORMAT": _quoted("DEG"),
        "APPARENT": _quoted("AIRLESS"),
        "EXTRA_PREC": _quoted("YES"),
    }
    return HORIZONS_ENDPOINT + "?" + urllib.parse.urlencode(params)


def _cache_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]


def fetch_text(url: str, cache_dir: Path, refresh: bool = False, timeout: int = 30) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"horizons_{_cache_key(url)}.txt"
    if cache_file.exists() and not refresh:
        return cache_file.read_text(encoding="utf-8")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "PlanetaryAppearanceRenderer/2.10.7 (+educational astronomy graphic)"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8")
        raise HorizonsError(f"Could not retrieve JPL Horizons data: {exc}") from exc

    if "$$SOE" not in text or "$$EOE" not in text:
        raise HorizonsError("Horizons response did not contain an ephemeris table.\n" + text[:1200])

    cache_file.write_text(text, encoding="utf-8")
    return text


def _parse_radii(text: str, spec: PlanetSpec) -> Tuple[float, float]:
    # Typical Horizons object-summary line:
    # Target radii    : 71492.0, 71492.0, 66854.0 km
    patterns = [
        r"Target\s+radii\s*:\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*km",
        r"Target\s+radius\s*:\s*([0-9.]+)\s*km",
    ]
    m = re.search(patterns[0], text, flags=re.IGNORECASE)
    if m:
        a, b, c = map(float, m.groups())
        return max(a, b), c
    m = re.search(patterns[1], text, flags=re.IGNORECASE)
    if m:
        r = float(m.group(1))
        return r, r
    return spec.fallback_r_eq_km, spec.fallback_r_pol_km


def _float_value(value: str, label: str) -> float:
    s = value.strip().replace("−", "-")
    if s.lower() in {"n.a.", "na", "", "--"}:
        raise HorizonsError(f"Horizons did not provide a numeric value for {label}.")
    try:
        return float(s)
    except ValueError as exc:
        raise HorizonsError(f"Could not parse {label}={value!r} from Horizons output.") from exc


def parse_horizons_response(text: str, spec: PlanetSpec, source_url: str) -> PlanetEphemeris:
    lines = text.splitlines()
    try:
        soe = next(i for i, line in enumerate(lines) if line.strip() == "$$SOE")
        eoe = next(i for i, line in enumerate(lines) if line.strip() == "$$EOE")
    except StopIteration as exc:
        raise HorizonsError("Malformed Horizons response: missing $$SOE/$$EOE markers.") from exc

    header_idx = None
    for i in range(soe - 1, max(-1, soe - 12), -1):
        if "Date__(UT)" in lines[i] and "," in lines[i]:
            header_idx = i
            break
    if header_idx is None:
        raise HorizonsError("Could not locate Horizons CSV header.")

    data_line = next((line for line in lines[soe + 1:eoe] if line.strip()), None)
    if data_line is None:
        raise HorizonsError("Horizons returned no ephemeris row for the requested epoch.")

    header = next(csv.reader([lines[header_idx]], skipinitialspace=True))
    row = next(csv.reader([data_line], skipinitialspace=True))
    header = [h.strip() for h in header]
    row = [v.strip() for v in row]

    # Pad because CSV tables commonly end with a trailing comma.
    if len(row) < len(header):
        row += [""] * (len(header) - len(row))

    index: Dict[str, int] = {}
    for i, h in enumerate(header):
        if h and h not in index:
            index[h] = i

    def get(*aliases: str) -> str:
        for alias in aliases:
            if alias in index and index[alias] < len(row):
                return row[index[alias]]
        # tolerant partial-label matching for Horizons spelling changes
        for alias in aliases:
            for h, i in index.items():
                if h.lower().startswith(alias.lower()) and i < len(row):
                    return row[i]
        raise HorizonsError(f"Expected column {aliases!r} not found. Header was: {header}")

    req = {
        "epoch": get("Date__(UT)__HR:MN:SS", "Date__(UT)__HR:MN"),
        "mag": get("APmag"),
        "illum": get("Illu%"),
        "diam": get("Ang-diam"),
        "obs_lon": get("ObsSub-LON"),
        "obs_lat": get("ObsSub-LAT"),
        "sun_lon": get("SunSub-LON"),
        "sun_lat": get("SunSub-LAT"),
        "sun_pa": get("SN.ang"),
        "sun_dist": get("SN.dist", "SN.ds"),
        "pole_pa": get("NP.ang"),
        "pole_dist": get("NP.dist", "NP.ds"),
        "phase": get("S-T-O"),
    }
    r_eq, r_pol = _parse_radii(text, spec)

    return PlanetEphemeris(
        name=spec.name,
        horizons_id=spec.horizons_id,
        epoch_utc=req["epoch"],
        magnitude_v=_float_value(req["mag"], "APmag"),
        illuminated_percent=_float_value(req["illum"], "Illu%"),
        angular_diameter_arcsec=_float_value(req["diam"], "Ang-diam"),
        observer_sub_lon_deg=_float_value(req["obs_lon"], "ObsSub-LON"),
        observer_sub_lat_deg=_float_value(req["obs_lat"], "ObsSub-LAT"),
        solar_sub_lon_deg=_float_value(req["sun_lon"], "SunSub-LON"),
        solar_sub_lat_deg=_float_value(req["sun_lat"], "SunSub-LAT"),
        subsolar_pa_deg=_float_value(req["sun_pa"], "SN.ang"),
        subsolar_distance_arcsec=_float_value(req["sun_dist"], "SN.dist"),
        north_pole_pa_deg=_float_value(req["pole_pa"], "NP.ang"),
        north_pole_distance_arcsec=_float_value(req["pole_dist"], "NP.dist"),
        phase_angle_deg=_float_value(req["phase"], "S-T-O"),
        equatorial_radius_km=r_eq,
        polar_radius_km=r_pol,
        source_url=source_url,
        raw_header=header,
        raw_row=row,
    )


def get_ephemerides(epoch: dt.datetime, cache_dir: Path, refresh: bool = False) -> List[PlanetEphemeris]:
    results: List[PlanetEphemeris] = []
    for spec in PLANETS:
        url = build_horizons_url(spec, epoch)
        text = fetch_text(url, cache_dir=cache_dir, refresh=refresh)
        results.append(parse_horizons_response(text, spec, url))
    return results


def _normalize(v: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, eps)


def _horizons_pa_screen_components(pa_deg: float) -> Tuple[float, float]:
    """Convert a Horizons sky position angle to west-right screen x/y.

    Horizons position angles are referenced from celestial north toward east.
    The rendered figure is north-up with west to the right, hence east lies to
    screen-left. Therefore a PA of +90 deg must map to x=-1, y=0.
    """
    pa = math.radians(pa_deg)
    return -math.sin(pa), math.cos(pa)


def _spin_axis_camera(eph: PlanetEphemeris) -> np.ndarray:
    """North spin-axis unit vector in camera coordinates.

    Camera convention: +x west on sky, +y celestial north, +z toward observer.
    """
    sx, sy = _horizons_pa_screen_components(eph.north_pole_pa_deg)
    b = math.radians(eph.observer_sub_lat_deg)
    return np.array([
        math.cos(b) * sx,
        math.cos(b) * sy,
        math.sin(b),
    ], dtype=float)


def _sun_vector_camera(eph: PlanetEphemeris) -> np.ndarray:
    """Unit vector from planet toward the Sun in camera coordinates.

    SN.ang is treated with the same Horizons sky-PA convention as NP.ang.
    This is essential after adopting north-up, west-right presentation; using
    the opposite x sign mirrors the illuminated limb.
    """
    sx, sy = _horizons_pa_screen_components(eph.subsolar_pa_deg)
    alpha = math.radians(eph.phase_angle_deg)
    return np.array([
        math.sin(alpha) * sx,
        math.sin(alpha) * sy,
        math.cos(alpha),
    ], dtype=float)


def _ellipsoid_q(spin_axis: np.ndarray, polar_ratio: float) -> np.ndarray:
    # Ellipsoid with equatorial radius a=1 and polar radius c=polar_ratio.
    # Q satisfies r.T @ Q @ r = 1.
    n = spin_axis.reshape(3, 1)
    return np.eye(3) + (1.0 / (polar_ratio * polar_ratio) - 1.0) * (n @ n.T)


def _front_surface(X: np.ndarray, Y: np.ndarray, Q: np.ndarray):
    A = Q[2, 2]
    B = 2.0 * (Q[0, 2] * X + Q[1, 2] * Y)
    C = Q[0, 0] * X * X + 2.0 * Q[0, 1] * X * Y + Q[1, 1] * Y * Y - 1.0
    D = B * B - 4.0 * A * C
    mask = D >= 0.0
    Z = np.zeros_like(X)
    sqrtD = np.sqrt(np.maximum(D, 0.0))
    Z[mask] = (-B[mask] + sqrtD[mask]) / (2.0 * A)
    return mask, Z, D


def _body_lat_lon(points: np.ndarray, spin_axis: np.ndarray, polar_ratio: float) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate body latitude/longitude for procedural texture mapping."""
    k = np.array([0.0, 0.0, 1.0])
    e0 = k - np.dot(k, spin_axis) * spin_axis
    if np.linalg.norm(e0) < 1e-7:
        trial = np.array([1.0, 0.0, 0.0])
        e0 = trial - np.dot(trial, spin_axis) * spin_axis
    e0 = e0 / np.linalg.norm(e0)
    east = np.cross(spin_axis, e0)
    east = east / np.linalg.norm(east)

    xb = points @ e0
    yb = points @ east
    zb = points @ spin_axis
    lat = np.arcsin(np.clip(zb / polar_ratio, -1.0, 1.0))
    lon = np.arctan2(yb, xb)
    return lat, lon


def _gauss(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _asset_search_paths() -> List[Path]:
    root = Path(__file__).resolve().parent
    return [root / 'assets' / 'overrides', root / 'assets' / 'maps', root / 'textures']


def _texture_path(name: str) -> Optional[Path]:
    fname = MAP_ASSET_FILES.get(name)
    if not fname:
        return None
    for base in _asset_search_paths():
        candidate = base / fname
        if candidate.exists():
            return candidate
    # Backward compatibility with old filenames in textures/
    legacy = {
        'Mars': 'mars_texture.png',
        'Jupiter': 'jupiter_texture.png',
        'Saturn': 'saturn_texture.png',
    }
    for base in _asset_search_paths():
        candidate = base / legacy[name]
        if candidate.exists():
            return candidate
    return None


def _load_texture_map(name: str) -> Optional[np.ndarray]:
    if name in _TEXTURE_CACHE:
        return _TEXTURE_CACHE[name]
    path = _texture_path(name)
    if path is None or not path.exists():
        _TEXTURE_CACHE[name] = None
        return None
    arr = plt.imread(path)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[-1] == 4:
        alpha = arr[..., 3:4]
        arr = arr[..., :3] * alpha + (1.0 - alpha)
    arr = np.asarray(arr[..., :3], dtype=float)
    if arr.max() > 1.0:
        arr = arr / 255.0
    _TEXTURE_CACHE[name] = np.clip(arr, 0.0, 1.0)
    return _TEXTURE_CACHE[name]


def _sample_texture_map(tex: np.ndarray, lat: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    h, w = tex.shape[:2]
    u = (np.mod(lon_deg, 360.0) / 360.0) * (w - 1)
    v = ((90.0 - np.degrees(lat)) / 180.0) * (h - 1)
    x0 = np.floor(u).astype(int)
    y0 = np.floor(v).astype(int)
    x1 = (x0 + 1) % w
    y1 = np.clip(y0 + 1, 0, h - 1)
    dx = (u - x0)[..., None]
    dy = (v - y0)[..., None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    c0 = c00 * (1.0 - dx) + c10 * dx
    c1 = c01 * (1.0 - dx) + c11 * dx
    return c0 * (1.0 - dy) + c1 * dy


def _sample_map_asset(spec: PlanetSpec, eph: PlanetEphemeris, lat: np.ndarray, lon: np.ndarray) -> Optional[np.ndarray]:
    tex = _load_texture_map(spec.name)
    if tex is None:
        return None
    lon_deg = np.mod(eph.observer_sub_lon_deg + np.degrees(lon), 360.0)
    rgb = _sample_texture_map(tex, lat, lon_deg)
    return np.clip(rgb, 0.0, 1.0)


def _surface_rgb(spec: PlanetSpec, eph: PlanetEphemeris, lat: np.ndarray, lon: np.ndarray,
                 use_texture_maps: bool = True) -> np.ndarray:
    """Return surface RGB, using local map assets where available."""
    latd = np.degrees(lat)

    if use_texture_maps and spec.name in MAP_ASSET_FILES:
        sampled = _sample_map_asset(spec, eph, lat, lon)
        if sampled is not None:
            rgb = sampled.copy()
            if spec.kind == "mars":
                # Keep a modest polar-cap cue on top of the base texture.
                cap = np.clip((np.abs(latd) - 72.0) / 10.0, 0.0, 1.0)
                rgb = rgb * (1.0 - 0.34 * cap[..., None]) + np.ones_like(rgb) * (0.92 * cap[..., None])
            return np.clip(rgb, 0.0, 1.0)

    # Fallback procedural rendering.
    base = np.array(spec.base_rgb, dtype=float)
    rgb = np.broadcast_to(base, lat.shape + (3,)).copy()

    if spec.kind == "mercury":
        mott = (0.08 * np.sin(11 * lon + 3 * lat) +
                0.045 * np.sin(23 * lon - 8 * lat) +
                0.025 * np.cos(37 * lon + 17 * lat))
        rgb *= (1.0 + mott[..., None])

    elif spec.kind == "venus":
        clouds = (0.045 * np.sin(9 * lon + 5 * lat) +
                  0.025 * np.sin(17 * lon - 3 * lat))
        rgb *= (1.0 + clouds[..., None])
        rgb[..., 0] *= 1.03
        rgb[..., 2] *= 0.96

    elif spec.kind == "mars":
        albedo = (0.12 * np.sin(2.0 * lon + 0.7) * np.cos(2.7 * lat)
                  + 0.07 * np.sin(5.0 * lon - 1.3) * np.cos(5.0 * lat)
                  - 0.06 * _gauss(latd, 15, 16))
        rgb *= (1.0 + albedo[..., None])
        cap = np.clip((np.abs(latd) - 67.0) / 13.0, 0.0, 1.0)
        rgb = rgb * (1.0 - 0.55 * cap[..., None]) + np.ones_like(rgb) * (0.86 * cap[..., None])

    elif spec.kind == "jupiter":
        belt = (0.22 * _gauss(latd, 7, 4.0) +
                0.18 * _gauss(latd, -7, 4.0) +
                0.20 * _gauss(latd, 20, 5.0) +
                0.18 * _gauss(latd, -20, 5.0) +
                0.10 * _gauss(latd, 35, 7.0) +
                0.09 * _gauss(latd, -35, 7.0))
        wave = 0.025 * np.sin(12 * lon + 0.12 * latd) + 0.015 * np.sin(27 * lon - 0.2 * latd)
        rgb[..., 0] *= 1.0 - 0.45 * belt + wave
        rgb[..., 1] *= 1.0 - 0.35 * belt + 0.5 * wave
        rgb[..., 2] *= 1.0 - 0.25 * belt + 0.3 * wave
        equatorial_zone = 0.07 * _gauss(latd, 0, 4.5)
        rgb += equatorial_zone[..., None]

    elif spec.kind == "saturn":
        belt = (0.06 * _gauss(latd, 10, 5) +
                0.05 * _gauss(latd, -10, 5) +
                0.08 * _gauss(latd, 28, 8) +
                0.07 * _gauss(latd, -28, 8))
        waves = 0.012 * np.sin(15 * lon + 0.1 * latd)
        rgb *= (1.0 - belt[..., None] + waves[..., None])

    elif spec.kind == "uranus":
        band = 0.025 * np.cos(3 * lat) + 0.01 * np.sin(9 * lat)
        rgb *= (1.0 + band[..., None])

    elif spec.kind == "neptune":
        band = 0.045 * np.cos(5 * lat) + 0.018 * np.sin(13 * lat + 2 * lon)
        rgb *= (1.0 + band[..., None])
        streak = 0.08 * _gauss(latd, -35, 5) * (0.5 + 0.5 * np.cos(4 * lon))
        rgb += streak[..., None] * np.array([0.45, 0.55, 0.65])

    return np.clip(rgb, 0.0, 1.0)


def _ring_properties(rho: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return simple Saturn ring RGB and opacity as a function of radius.

    Radii are in Saturn equatorial radii. Main rings only; intentionally simple.
    """
    rgb = np.zeros(rho.shape + (3,), dtype=float)
    alpha = np.zeros_like(rho)

    def zone(r0, r1, color, opacity):
        m = (rho >= r0) & (rho < r1)
        rgb[m] = color
        alpha[m] = opacity

    zone(1.235, 1.525, (0.66, 0.63, 0.57), 0.38)  # C ring
    zone(1.525, 1.950, (0.86, 0.81, 0.70), 0.88)  # B ring
    zone(1.950, 2.030, (0.20, 0.19, 0.17), 0.10)  # Cassini Division
    zone(2.030, 2.270, (0.77, 0.74, 0.67), 0.70)  # A ring

    # Subtle Encke gap.
    m = (rho >= 2.215) & (rho < 2.235)
    alpha[m] *= 0.18

    # Fine radial structure, restrained enough for print.
    texture = 0.035 * np.sin(120.0 * rho) + 0.02 * np.sin(250.0 * rho)
    rgb *= (1.0 + texture[..., None])
    return np.clip(rgb, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)


def _ring_shadow_mask(points: np.ndarray, Q: np.ndarray, sun: np.ndarray) -> np.ndarray:
    """True where a ring-plane point is in Saturn's parallel-ray globe shadow."""
    # Solve (p + t s)^T Q (p + t s) = 1 for t > 0 (toward Sun).
    A = float(sun @ Q @ sun)
    Qs = Q @ sun
    B = 2.0 * np.einsum("...i,i->...", points, Qs)
    C = np.einsum("...i,ij,...j->...", points, Q, points) - 1.0
    D = B * B - 4.0 * A * C
    sqrtD = np.sqrt(np.maximum(D, 0.0))
    t1 = (-B - sqrtD) / (2.0 * A)
    t2 = (-B + sqrtD) / (2.0 * A)
    return (D >= 0.0) & ((t1 > 1e-9) | (t2 > 1e-9))


def render_planet_scene(
    spec: PlanetSpec,
    eph: PlanetEphemeris,
    size_px: int = 900,
    use_texture_maps: bool = True,
) -> Tuple[np.ndarray, float]:
    """Render one planet (plus Saturn rings) to RGBA.

    Returns (image, scene_half_extent_in_equatorial_radii).
    """
    half = 2.43 if spec.kind == "saturn" else 1.14
    lin = np.linspace(-half, half, size_px)
    X, Y = np.meshgrid(lin, lin[::-1])  # array row 0 is +north

    n = _spin_axis_camera(eph)
    sun = _sun_vector_camera(eph)
    q = eph.polar_ratio
    Q = _ellipsoid_q(n, q)
    disk, Z, D = _front_surface(X, Y, Q)

    rgba = np.zeros((size_px, size_px, 4), dtype=float)

    # Planet surface.
    if np.any(disk):
        points = np.stack((X[disk], Y[disk], Z[disk]), axis=-1)
        normals = _normalize(points @ Q.T)
        mu = normals @ sun
        lat, lon = _body_lat_lon(points, n, q)
        surface = _surface_rgb(spec, eph, lat, lon, use_texture_maps=use_texture_maps)

        # Lit side: diffuse-like modulation. Night side is nearly black so the
        # geometric terminator remains visually exact.
        lit = mu > 0.0
        intensity = np.full(mu.shape, 0.025)
        intensity[lit] = 0.24 + 0.76 * np.sqrt(np.clip(mu[lit], 0.0, 1.0))

        # Mild limb darkening gives a spherical visual cue without moving the terminator.
        view_mu = np.clip(normals[:, 2], 0.0, 1.0)
        limb = 0.84 + 0.16 * np.sqrt(view_mu)
        planet_rgb = surface * (intensity * limb)[:, None]
        rgba[disk, :3] = np.clip(planet_rgb, 0.0, 1.0)
        rgba[disk, 3] = 1.0

    if spec.kind == "saturn":
        # Inverse projection of screen pixels onto the ring plane. The projected
        # spin-axis direction is p_hat; the ring major axis is perpendicular.
        Bobs = math.radians(eph.observer_sub_lat_deg)
        sinB = math.sin(Bobs)
        cosB = math.cos(Bobs)
        px_hat, py_hat = _horizons_pa_screen_components(eph.north_pole_pa_deg)
        p_hat = np.array([px_hat, py_hat])
        # Perpendicular projected ring-major-axis direction.
        l_hat = np.array([-py_hat, px_hat])
        U = X * l_hat[0] + Y * l_hat[1]
        V = X * p_hat[0] + Y * p_hat[1]

        # Around an exact ring-plane crossing the geometric projection collapses
        # to a line. A sub-pixel floor avoids numeric overflow while preserving
        # an effectively edge-on appearance.
        sinB_geom = sinB
        sinB_draw = math.copysign(max(abs(sinB), 0.0025), sinB if sinB != 0 else 1.0)
        rho = np.sqrt(U * U + (V / sinB_draw) ** 2)
        ring_rgb, ring_alpha = _ring_properties(rho)
        ring = ring_alpha > 0.0

        # Approximate actual 3D depth from ring-plane equation n.r = 0.
        if abs(sinB_geom) >= 0.0025:
            ring_z = -V * cosB / sinB_geom
        else:
            # At exact edge-on, choose depth from the sign along the ring minor
            # direction; visual difference is sub-pixel anyway.
            ring_z = -V * cosB / sinB_draw

        ring_pts = np.stack((X, Y, ring_z), axis=-1)

        # Is the ring face we see sunlit? If not, render more subdued.
        observer_face = np.sign(np.dot(n, np.array([0.0, 0.0, 1.0])))
        sun_face = np.sign(np.dot(n, sun))
        face_factor = 1.0 if observer_face == sun_face else 0.42
        ring_rgb *= face_factor

        shadow = ring & _ring_shadow_mask(ring_pts, Q, sun)
        ring_rgb[shadow] *= 0.16

        # Planet occlusion: ring point is behind the front planet surface if its
        # z-depth is less than the front ellipsoid intersection at this pixel.
        behind_planet = ring & disk & (ring_z < Z)
        visible_ring = ring & ~behind_planet

        # Alpha blend front/outside ring into the current scene.
        a = ring_alpha[visible_ring][..., None]
        current = rgba[visible_ring, :3]
        current_a = rgba[visible_ring, 3][..., None]
        rr = ring_rgb[visible_ring]
        # If there is planet underneath, ring overlays it. Otherwise retain ring alpha.
        out_rgb = rr * a + current * (1.0 - a)
        out_a = a + current_a * (1.0 - a)
        rgba[visible_ring, :3] = out_rgb
        rgba[visible_ring, 3] = out_a[:, 0]

    return np.clip(rgba, 0.0, 1.0), half


def _fmt_mag(x: float) -> str:
    minus = "−"
    return (f"{x:+.2f}").replace("-", minus)


def _fmt_diam(x: float) -> str:
    if x >= 10:
        return f"{x:.1f}″"
    return f"{x:.2f}″" if x < 3 else f"{x:.1f}″"


def _month_title(epoch: dt.datetime) -> str:
    return epoch.strftime("%B %Y")


def build_month_epochs(month_epoch: dt.datetime) -> Tuple[dt.datetime, dt.datetime, dt.datetime]:
    y = month_epoch.year
    m = month_epoch.month
    last_day = calendar.monthrange(y, m)[1]
    tz = dt.timezone.utc
    start = dt.datetime(y, m, 1, 0, 0, tzinfo=tz)
    mid = dt.datetime(y, m, 15, 0, 0, tzinfo=tz)
    end = dt.datetime(y, m, last_day, 0, 0, tzinfo=tz)
    return start, mid, end


def _short_day_month(value: dt.datetime) -> str:
    try:
        return value.strftime('%-d %b')
    except Exception:
        try:
            return value.strftime('%#d %b')
        except Exception:
            return value.strftime('%d %b').lstrip('0')


def build_display_entries_for_single_epoch(ephemerides: Sequence[PlanetEphemeris], epoch: dt.datetime) -> List[PlanetEphemeris]:
    return list(ephemerides)


def build_display_entries_for_month(month_epoch: dt.datetime, cache_dir: Path, refresh: bool = False) -> Tuple[Dict[str, object], Tuple[dt.datetime, dt.datetime, dt.datetime]]:
    start, mid, end = build_month_epochs(month_epoch)
    eph_start = get_ephemerides(start, cache_dir, refresh=refresh)
    eph_mid = get_ephemerides(mid, cache_dir, refresh=refresh)
    eph_end = get_ephemerides(end, cache_dir, refresh=refresh)
    by_time = {
        'start': {e.name: e for e in eph_start},
        'mid': {e.name: e for e in eph_mid},
        'end': {e.name: e for e in eph_end},
    }
    payload = {
        'start': start,
        'mid': mid,
        'end': end,
        'by_time': by_time,
        'all_ephemerides': eph_start + eph_mid + eph_end,
    }
    return payload, (start, mid, end)


def build_month_subtitle(epoch: dt.datetime, start: dt.datetime, mid: dt.datetime, end: dt.datetime, mercury_venus_triplets: bool = False) -> str:
    if mercury_venus_triplets:
        return (
            f"Mercury and Venus shown for {_short_day_month(start)}, {_short_day_month(mid)} and {_short_day_month(end)} {epoch:%Y}  •  "
            f"Mars, Jupiter, Saturn, Uranus and Neptune shown for {_short_day_month(mid)}  •  all disks shown at one angular scale"
        )
    return (
        f"Geocentric appearance for {_short_day_month(mid)} {epoch:%Y}  •  all disks shown at one angular scale"
    )


def _display_width_arcsec(eph: PlanetEphemeris) -> float:
    return eph.angular_diameter_arcsec * (2.27 if eph.name == 'Saturn' else 1.0)


def _display_height_arcsec(eph: PlanetEphemeris) -> float:
    if eph.name == 'Saturn':
        B = abs(math.sin(math.radians(eph.observer_sub_lat_deg)))
        return max(eph.angular_diameter_arcsec * eph.polar_ratio, eph.angular_diameter_arcsec * 2.27 * B)
    return eph.angular_diameter_arcsec


def _plot_planet(ax, xc: float, yc: float, eph: PlanetEphemeris, spec_by_name: Dict[str, PlanetSpec],
                 use_texture_maps: bool = True) -> None:
    spec = spec_by_name[eph.name]
    px = 1150 if eph.name == 'Saturn' else 900
    image, half = render_planet_scene(spec, eph, size_px=px, use_texture_maps=use_texture_maps)
    r = eph.angular_diameter_arcsec / 2.0
    extent = [xc - half * r, xc + half * r, yc - half * r, yc + half * r]
    ax.imshow(image, extent=extent, interpolation='lanczos', zorder=3)


def _save_figure(fig, outputs: Sequence[Path], bg: str, dpi: int, canvas_aspect: str = 'auto') -> None:
    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)
        fmt = output.suffix.lower().lstrip('.')
        if fmt not in {'png', 'svg', 'pdf'}:
            raise ValueError(f'Unsupported output format: {output}')
        save_kw = {'facecolor': bg}
        if fmt == 'png':
            save_kw['dpi'] = dpi
        if canvas_aspect == 'auto':
            save_kw.update({'bbox_inches': 'tight', 'pad_inches': 0.10})
        else:
            save_kw.update({'bbox_inches': None, 'pad_inches': 0.0})
        fig.savefig(output, format=fmt, **save_kw)

def show_output_image(image_path: Path, title: Optional[str] = None, block: bool = True) -> None:
    img = plt.imread(image_path)
    height, width = img.shape[:2]
    fig_w = 12.0
    fig_h = max(4.0, fig_w * height / max(width, 1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), num=title or 'Planetary appearance preview')
    try:
        fig.canvas.manager.set_window_title(title or 'Planetary appearance preview')
    except Exception:
        pass
    ax.imshow(img)
    ax.axis('off')
    fig.tight_layout(pad=0)
    plt.show(block=block)
    if not block:
        plt.pause(0.001)

def render_publication_figure_month(
    month_payload: Dict[str, object],
    epoch: dt.datetime,
    outputs: Sequence[Path],
    theme: str = "dark",
    dpi: int = 600,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    mercury_venus_triplets: bool = False,
    surface_note: bool = True,
    canvas_aspect: str = 'auto',
    use_texture_maps: bool = True,
) -> None:
    spec_by_name = {p.name: p for p in PLANETS}

    if theme == "dark":
        bg = "#071019"
        fg = "#F2F5F7"
        muted = "#AEBBC6"
        line = "#7E919E"
    else:
        bg = "#FFFFFF"
        fg = "#14202A"
        muted = "#536572"
        line = "#83939D"

    by_time = month_payload['by_time']
    start_epoch = month_payload['start']
    mid_epoch = month_payload['mid']
    end_epoch = month_payload['end']

    def single_item(name: str):
        eph = by_time['mid'][name]
        return {
            'name': name,
            'kind': 'single',
            'ephs': [eph],
            'date_labels': [_short_day_month(mid_epoch)],
            'group_width': max(46.0, 1.22 * _display_width_arcsec(eph)),
            'height': _display_height_arcsec(eph),
        }

    def triplet_item(name: str):
        ephs = [by_time['start'][name], by_time['mid'][name], by_time['end'][name]]
        local_max = max(_display_width_arcsec(e) for e in ephs)
        delta = max(1.10 * local_max + 2.0, 13.0)  # keep real apparent disks separate
        group_width = 2.0 * delta + local_max + 8.0
        height = max(_display_height_arcsec(e) for e in ephs)
        return {
            'name': name,
            'kind': 'triplet',
            'ephs': ephs,
            'date_labels': [_short_day_month(start_epoch), _short_day_month(mid_epoch), _short_day_month(end_epoch)],
            'delta': delta,
            'group_width': group_width,
            'height': height,
        }

    top_groups = [triplet_item('Mercury') if mercury_venus_triplets else single_item('Mercury'),
                  triplet_item('Venus') if mercury_venus_triplets else single_item('Venus'),
                  single_item('Mars')]
    bottom_groups = [single_item('Jupiter'), single_item('Saturn'), single_item('Uranus'), single_item('Neptune')]

    all_eph = []
    for g in top_groups + bottom_groups:
        all_eph.extend(g['ephs'])
    max_width = max(_display_width_arcsec(e) for e in all_eph)
    max_height = max(_display_height_arcsec(e) for e in all_eph)

    def compute_row_centers(groups: Sequence[Dict[str, object]], gap: float, x_margin: float) -> Tuple[np.ndarray, float, float]:
        widths = [float(g['group_width']) for g in groups]
        total = sum(widths) + gap * (len(widths) - 1)
        left = -0.5 * total
        centers = []
        x = left
        for w in widths:
            centers.append(x + 0.5 * w)
            x += w + gap
        x_min = left - x_margin
        x_max = left + total + x_margin
        return np.array(centers), x_min, x_max

    hgap_top = max(18.0, 0.28 * max_width)
    hgap_bottom = max(18.0, 0.22 * max_width)
    x_margin = max(16.0, 0.35 * max_width)
    top_centers, x_min_top, x_max_top = compute_row_centers(top_groups, hgap_top, x_margin)
    bot_centers, x_min_bot, x_max_bot = compute_row_centers(bottom_groups, hgap_bottom, x_margin)
    x_min = min(x_min_top, x_min_bot)
    x_max = max(x_max_top, x_max_bot)

    top_row_half = max(float(g['height']) for g in top_groups) / 2.0
    bot_row_half = max(float(g['height']) for g in bottom_groups) / 2.0

    # Each visual row is a four-part band: names, disks, dates, then data.
    # Positions are shared across every group in the row, so nothing staggers vertically.
    name_to_disk_gap = 13.0
    date_gap = 5.0
    data_gap = 12.0
    data_line_step = 5.6
    inter_row_clearance = 22.0

    top_name_y = 0.0
    top_disk_y = top_name_y - top_row_half - name_to_disk_gap
    top_info_y = top_disk_y - top_row_half - date_gap - data_gap
    top_info_bottom = top_info_y - 2.0 * data_line_step

    bot_name_y = top_info_bottom - inter_row_clearance
    bot_disk_y = bot_name_y - bot_row_half - name_to_disk_gap
    bot_info_y = bot_disk_y - bot_row_half - date_gap - data_gap
    bot_info_bottom = bot_info_y - 2.0 * data_line_step

    y_max = top_name_y + 9.0
    y_min = bot_info_bottom - 9.0

    data_aspect = (x_max - x_min) / (y_max - y_min)
    if canvas_aspect == '16:9':
        fig_width, fig_height = 16.0, 9.0
        main_ratio, foot_ratio = 7.95, 1.05
    else:
        fig_width = 16.0
        main_height = fig_width / data_aspect
        fig_height = max(9.8, main_height + 1.9)
        main_ratio, foot_ratio = main_height, 0.70

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=dpi, facecolor=bg)
    gs = fig.add_gridspec(2, 1, height_ratios=[main_ratio, foot_ratio], hspace=0.0)
    ax = fig.add_subplot(gs[0])
    foot_ax = fig.add_subplot(gs[1])
    ax.set_facecolor(bg)
    foot_ax.set_facecolor(bg)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')

    def group_lines_triplet(ephs: Sequence[PlanetEphemeris]):
        diam = '  ·  '.join(_fmt_diam(e.angular_diameter_arcsec) for e in ephs)
        illum = '  ·  '.join(f"{e.illuminated_percent:.0f}%" for e in ephs)
        mag = '  ·  '.join(_fmt_mag(e.magnitude_v) for e in ephs)
        return [f"Diam.  {diam}", f"Illum.  {illum}", f"Mag.  {mag}"]

    def group_lines_single(eph: PlanetEphemeris):
        return [
            f"Diam.  {_fmt_diam(eph.angular_diameter_arcsec)}",
            f"Illum.  {eph.illuminated_percent:.1f}%",
            f"Mag.  {_fmt_mag(eph.magnitude_v)}",
        ]

    def draw_group(group: Dict[str, object], xc: float, name_y: float, disk_y: float, info_y: float) -> None:
        name = group['name']
        kind = group['kind']
        ephs = group['ephs']
        ax.text(xc, name_y, name, ha='center', va='center',
                color=fg, fontsize=13, fontweight='bold')

        if kind == 'triplet':
            d = float(group['delta'])
            coords = [(xc - d, disk_y), (xc, disk_y), (xc + d, disk_y)]
            for (px, py), eph, dlabel in zip(coords, ephs, group['date_labels']):
                _plot_planet(ax, px, py, eph, spec_by_name, use_texture_maps=use_texture_maps)
                ax.text(px, py - eph.angular_diameter_arcsec / 2.0 - date_gap,
                        dlabel, ha='center', va='top', color=muted, fontsize=7.2)
            lines = group_lines_triplet(ephs)
        else:
            eph = ephs[0]
            _plot_planet(ax, xc, disk_y, eph, spec_by_name, use_texture_maps=use_texture_maps)
            ax.text(xc, disk_y - eph.angular_diameter_arcsec / 2.0 - date_gap,
                    group['date_labels'][0], ha='center', va='top', color=muted, fontsize=7.2)
            lines = group_lines_single(eph)

        for i, line_text in enumerate(lines):
            ax.text(xc, info_y - data_line_step * i, line_text,
                    ha='center', va='top', color=muted, fontsize=7.4)

    for g, xc in zip(top_groups, top_centers):
        draw_group(g, float(xc), top_name_y, top_disk_y, top_info_y)
    for g, xc in zip(bottom_groups, bot_centers):
        draw_group(g, float(xc), bot_name_y, bot_disk_y, bot_info_y)

    main_title = title or f"Planetary appearances from Earth — {_month_title(epoch)}"
    fig.suptitle(main_title, color=fg, fontsize=24, fontweight='bold', y=0.982)
    fig.text(0.5, 0.944, subtitle or build_month_subtitle(epoch, start_epoch, mid_epoch, end_epoch, mercury_venus_triplets=mercury_venus_triplets),
             color=muted, fontsize=10.0, ha='center', va='top')

    foot_ax.set_xlim(0, 1)
    foot_ax.set_ylim(0, 1)
    foot_ax.axis('off')
    foot_ax.plot([0.03, 0.97], [0.88, 0.88], color=line, lw=0.55, alpha=0.65)
    foot_ax.text(0.03, 0.55, '10″ angular scale', color=muted, fontsize=8, ha='left', va='center')
    # Resolve the final figure geometry first; footer coordinates are fractional,
    # whereas the planet axes use arcseconds. Convert through display pixels.
    if canvas_aspect == '16:9':
        fig.subplots_adjust(left=0.025, right=0.985, top=0.915, bottom=0.035)
    else:
        fig.subplots_adjust(left=0.025, right=0.985, top=0.910, bottom=0.030)
    fig.canvas.draw()
    bar_frac = (ax.transData.transform((10.0, 0.0))[0] - ax.transData.transform((0.0, 0.0))[0]) / foot_ax.bbox.width
    x0 = 0.13
    foot_ax.plot([x0, x0 + bar_frac], [0.55, 0.55], color=fg, lw=1.2)
    foot_ax.plot([x0, x0], [0.46, 0.64], color=fg, lw=0.9)
    foot_ax.plot([x0 + bar_frac, x0 + bar_frac], [0.46, 0.64], color=fg, lw=0.9)
    foot_ax.text(0.97, 0.66, 'Ephemeris: NASA/JPL Horizons', color=muted, fontsize=8, ha='right', va='center')
    foot_ax.text(0.97, 0.46, 'Orientation: North up, west right', color=muted, fontsize=7.8, ha='right', va='center')
    if surface_note:
        note = ('Geometry is ephemeris-driven; Mars/Jupiter/Saturn use local map assets.'
                if use_texture_maps else
                'Geometry is ephemeris-driven; surface/cloud detail is schematic.')
        foot_ax.text(0.97, 0.27, note,
                     color=muted, fontsize=7.2, ha='right', va='center')

    if canvas_aspect == '16:9':
        fig.subplots_adjust(left=0.025, right=0.985, top=0.915, bottom=0.035)
    else:
        fig.subplots_adjust(left=0.025, right=0.985, top=0.910, bottom=0.030)
    _save_figure(fig, outputs, bg, dpi, canvas_aspect=canvas_aspect)
    plt.close(fig)


def render_publication_figure(
    ephemerides: Sequence[PlanetEphemeris],
    epoch: dt.datetime,
    outputs: Sequence[Path],
    theme: str = "dark",
    dpi: int = 600,
    title: Optional[str] = None,
    surface_note: bool = True,
    canvas_aspect: str = 'auto',
    use_texture_maps: bool = True,
) -> None:
    spec_by_name = {p.name: p for p in PLANETS}

    if theme == "dark":
        bg = "#071019"
        fg = "#F2F5F7"
        muted = "#AEBBC6"
        line = "#7E919E"
    else:
        bg = "#FFFFFF"
        fg = "#14202A"
        muted = "#536572"
        line = "#83939D"

    widths = []
    heights = []
    for eph in ephemerides:
        widths.append(_display_width_arcsec(eph))
        heights.append(_display_height_arcsec(eph))

    max_width = max(widths)
    max_height = max(heights)
    spacing = max(50.0, 1.22 * max_width)
    centers = np.arange(len(ephemerides), dtype=float) * spacing
    x_min = centers[0] - 0.62 * spacing
    x_max = centers[-1] + 0.62 * spacing
    y_half = max(18.0, 0.68 * max_height)

    data_aspect = (x_max - x_min) / (2.0 * y_half)
    if canvas_aspect == '16:9':
        fig_width, fig_height = 16.0, 9.0
        planet_ratio, label_ratio, foot_ratio = 4.5, 2.1, 0.9
    else:
        fig_width = 16.0
        planet_height = fig_width / data_aspect
        fig_height = max(8.2, planet_height + 4.0)
        planet_ratio, label_ratio, foot_ratio = planet_height, 2.05, 0.70

    fig = plt.figure(figsize=(fig_width, fig_height), dpi=dpi, facecolor=bg)
    gs = fig.add_gridspec(3, 1, height_ratios=[planet_ratio, label_ratio, foot_ratio], hspace=0.00)
    ax = fig.add_subplot(gs[0])
    label_ax = fig.add_subplot(gs[1], sharex=ax)
    foot_ax = fig.add_subplot(gs[2])
    for a in (ax, label_ax, foot_ax):
        a.set_facecolor(bg)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-y_half, y_half)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    for xc, eph in zip(centers, ephemerides):
        _plot_planet(ax, float(xc), 0.0, eph, spec_by_name, use_texture_maps=use_texture_maps)

    main_title = title or f"Planetary appearances from Earth — {_month_title(epoch)}"
    fig.suptitle(main_title, color=fg, fontsize=25, fontweight="bold", y=0.982)
    fig.text(
        0.5, 0.940,
        f"Geocentric appearance at {epoch.astimezone(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  •  all disks shown at one angular scale",
        color=muted, fontsize=10.5, ha="center", va="top"
    )

    label_ax.set_xlim(x_min, x_max)
    label_ax.set_ylim(0, 1)
    label_ax.axis("off")
    for xc, eph in zip(centers, ephemerides):
        label_ax.text(xc, 0.78, eph.name, ha="center", va="center", color=fg, fontsize=13, fontweight="bold")
        label_ax.text(xc, 0.56, f"Angular diameter  {_fmt_diam(eph.angular_diameter_arcsec)}", ha="center", va="center", color=muted, fontsize=8.3)
        label_ax.text(xc, 0.38, f"Illuminated  {eph.illuminated_percent:.1f}%", ha="center", va="center", color=muted, fontsize=8.3)
        label_ax.text(xc, 0.20, f"V magnitude  {_fmt_mag(eph.magnitude_v)}", ha="center", va="center", color=muted, fontsize=8.3)

    foot_ax.set_xlim(0, 1)
    foot_ax.set_ylim(0, 1)
    foot_ax.axis("off")
    foot_ax.plot([0.03, 0.97], [0.88, 0.88], color=line, lw=0.55, alpha=0.65)
    foot_ax.text(0.03, 0.55, "10″ angular scale", color=muted, fontsize=8, ha="left", va="center")
    # Resolve the final figure geometry first; footer coordinates are fractional,
    # whereas the planet axes use arcseconds. Convert through display pixels.
    if canvas_aspect == '16:9':
        fig.subplots_adjust(left=0.025, right=0.985, top=0.910, bottom=0.035)
    else:
        fig.subplots_adjust(left=0.025, right=0.985, top=0.900, bottom=0.030)
    fig.canvas.draw()
    bar_frac = (ax.transData.transform((10.0, 0.0))[0] - ax.transData.transform((0.0, 0.0))[0]) / foot_ax.bbox.width
    x0 = 0.13
    foot_ax.plot([x0, x0 + bar_frac], [0.55, 0.55], color=fg, lw=1.2)
    foot_ax.plot([x0, x0], [0.46, 0.64], color=fg, lw=0.9)
    foot_ax.plot([x0 + bar_frac, x0 + bar_frac], [0.46, 0.64], color=fg, lw=0.9)
    foot_ax.text(0.97, 0.66, "Ephemeris: NASA/JPL Horizons", color=muted, fontsize=8, ha="right", va="center")
    foot_ax.text(0.97, 0.46, "Orientation: North up, west right", color=muted, fontsize=7.8, ha="right", va="center")
    if surface_note:
        note = ("Geometry is ephemeris-driven; Mars/Jupiter/Saturn use local map assets."
                if use_texture_maps else
                "Geometry is ephemeris-driven; surface/cloud detail is schematic.")
        foot_ax.text(0.97, 0.27, note, color=muted, fontsize=7.2, ha="right", va="center")

    if canvas_aspect == '16:9':
        fig.subplots_adjust(left=0.025, right=0.985, top=0.910, bottom=0.035)
    else:
        fig.subplots_adjust(left=0.025, right=0.985, top=0.900, bottom=0.030)
    _save_figure(fig, outputs, bg, dpi, canvas_aspect=canvas_aspect)
    plt.close(fig)


def write_metadata(ephemerides: Sequence[PlanetEphemeris], epoch: dt.datetime, path: Path) -> None:
    payload = {
        "renderer": "Planetary Appearance Renderer 2.10.7",
        "epoch_utc": epoch.astimezone(dt.timezone.utc).isoformat(),
        "observer": "geocentre (500@399)",
        "horizons_quantities": HORIZONS_QUANTITIES,
        "planets": [asdict(e) for e in ephemerides],
        "notes": [
            "All planet disks are plotted at one common angular scale.",
            "Jupiter and Saturn are rendered as projected oblate spheroids.",
            "Saturn rings use a simplified A/B/C-ring radial model and geometric globe shadow.",
            "Surface/cloud detail is schematic and not intended as exact cartographic longitude imagery.",
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_epoch(date_text: Optional[str], month_text: Optional[str]) -> dt.datetime:
    if date_text:
        s = date_text.strip().replace("Z", "+00:00")
        try:
            value = dt.datetime.fromisoformat(s)
        except ValueError:
            try:
                value = dt.datetime.strptime(s, "%Y-%m-%d")
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    "--date must be YYYY-MM-DD or ISO datetime, e.g. 2026-08-15T00:00"
                ) from exc
        if value.tzinfo is None:
            value = value.replace(tzinfo=dt.timezone.utc)
        return value.astimezone(dt.timezone.utc)

    if month_text:
        try:
            y, m = map(int, month_text.split("-"))
            return dt.datetime(y, m, 15, 0, 0, tzinfo=dt.timezone.utc)
        except Exception as exc:
            raise argparse.ArgumentTypeError("--month must be YYYY-MM, e.g. 2026-08") from exc

    now = dt.datetime.now(dt.timezone.utc)
    return dt.datetime(now.year, now.month, 15, tzinfo=dt.timezone.utc)


def output_paths(base: Path, formats: Sequence[str]) -> List[Path]:
    # If base already has a supported suffix and only one format is requested,
    # respect it. Otherwise treat base as the stem.
    if base.suffix.lower() in {".png", ".svg", ".pdf"} and len(formats) == 1:
        return [base]
    stem = base.with_suffix("")
    return [stem.with_suffix("." + fmt) for fmt in formats]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--month", help="Representative month YYYY-MM; defaults to the 15th at 00:00 UTC")
    g.add_argument("--date", help="Exact UTC epoch: YYYY-MM-DD or ISO datetime")
    p.add_argument("--output", "-o", default=None,
                   help="Output file/stem. Default: planetary_appearances_YYYY_MM")
    p.add_argument("--formats", default="png,svg",
                   help="Comma-separated: png,svg,pdf (default: png,svg)")
    p.add_argument("--theme", choices=["dark", "light"], default="dark")
    p.add_argument("--dpi", type=int, default=600, help="PNG resolution (default 600 dpi)")
    p.add_argument("--cache-dir", default=".planetary_renderer_cache")
    p.add_argument("--refresh", action="store_true", help="Ignore cached Horizons responses")
    p.add_argument("--no-metadata", action="store_true")
    p.add_argument("--title", default=None, help="Override graphic title")
    p.add_argument("--mercury-venus-triplets", action="store_true",
                   help="For month view, show Mercury and Venus as compact start/mid/end triplets")
    p.add_argument("--canvas-aspect", choices=['auto', '16:9'], default='auto',
                   help="Canvas aspect ratio for the final graphic (default: auto)")
    p.add_argument("--no-texture-maps", action="store_true",
                   help="Disable local map assets for Mars, Jupiter and Saturn")
    p.add_argument("--no-show", action="store_true",
                   help="Do not display the rendered image after saving")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        epoch = parse_epoch(args.date, args.month)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
        return 2

    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in {"png", "svg", "pdf"}]
    if bad:
        parser.error(f"Unsupported format(s): {', '.join(bad)}")

    default_stem = f"planetary_appearances_{epoch:%Y_%m}"
    base = Path(args.output or default_stem)
    outs = output_paths(base, formats)

    cache_dir = Path(args.cache_dir)
    if args.month:
        print(f"Fetching JPL Horizons physical ephemerides for month view: {epoch:%Y-%m} …")
        month_payload, (start, mid, end) = build_display_entries_for_month(epoch, cache_dir, refresh=args.refresh)
        for label, when in [('start', start), ('mid', mid), ('end', end)]:
            print(f"  {label:5s} epoch: {when:%Y-%m-%d %H:%M UTC}")
        print("Rendering …")
        subtitle = build_month_subtitle(epoch, start, mid, end, mercury_venus_triplets=args.mercury_venus_triplets)
        render_publication_figure_month(month_payload, epoch, outs, theme=args.theme, dpi=args.dpi,
                                        title=args.title, subtitle=subtitle,
                                        mercury_venus_triplets=args.mercury_venus_triplets,
                                        canvas_aspect=args.canvas_aspect,
                                        use_texture_maps=not args.no_texture_maps)
        metadata_ephemerides = month_payload['all_ephemerides']
    else:
        print(f"Fetching JPL Horizons physical ephemerides for {epoch:%Y-%m-%d %H:%M UTC} …")
        ephemerides = get_ephemerides(epoch, cache_dir, refresh=args.refresh)
        for e in ephemerides:
            print(f"  {e.name:8s}  {e.angular_diameter_arcsec:6.2f}″  "
                  f"{e.illuminated_percent:6.2f}%  V={e.magnitude_v:+.2f}  "
                  f"P={e.north_pole_pa_deg:+.2f}°")
        print("Rendering …")
        render_publication_figure(ephemerides, epoch, outs, theme=args.theme, dpi=args.dpi,
                                  title=args.title, canvas_aspect=args.canvas_aspect,
                                  use_texture_maps=not args.no_texture_maps)
        metadata_ephemerides = ephemerides
    for out in outs:
        print(f"Wrote {out}")

    if not args.no_metadata:
        meta = base.with_suffix("").with_suffix(".metadata.json")
        write_metadata(metadata_ephemerides, epoch, meta)
        print(f"Wrote {meta}")

    if not args.no_show:
        png_out = next((o for o in outs if o.suffix.lower() == '.png'), None)
        temp_preview = None
        if png_out is None:
            temp_preview = base.with_name(base.stem + '_preview.png')
            if args.month:
                render_publication_figure_month(month_payload, epoch, [temp_preview], theme=args.theme, dpi=args.dpi,
                                                title=args.title, subtitle=subtitle,
                                                mercury_venus_triplets=args.mercury_venus_triplets,
                                                canvas_aspect=args.canvas_aspect,
                                                use_texture_maps=not args.no_texture_maps)
            else:
                render_publication_figure(ephemerides, epoch, [temp_preview], theme=args.theme, dpi=args.dpi,
                                          title=args.title, canvas_aspect=args.canvas_aspect,
                                          use_texture_maps=not args.no_texture_maps)
            png_out = temp_preview
        show_output_image(png_out, title=args.title or f'Planetary appearances — {_month_title(epoch)}', block=True)
        if temp_preview is not None and temp_preview.exists():
            try:
                temp_preview.unlink()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
