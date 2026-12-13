"""Ray tracing for water-column samples through a sound-velocity profile.

The water-column readers (:mod:`mbes_tools.kmwcd`, :mod:`mbes_tools.wcd`) give,
for every beam, a pointing angle and amplitude samples at a known two-way travel
time. The other water-column modules place those samples with **straight rays**
and the single sound speed stored in the ping (the speed at the transducer):
``range = c · k / (2 · fs)``, ``across = range · sin(angle)``,
``depth = range · cos(angle)``. That is wrong in two ways once the water column
is not isovelocity:

* the range is scaled by the surface speed, not the speed along the path, so
  depths are stretched (about 1 % in the NE Pacific: ~20 m at 1,800 m), and
* the ray bends (Snell's law), which moves outer-beam samples sideways.

This module traces each beam through a layered profile instead.

1. **Profile** — :class:`SoundVelocityProfile` (depth, speed), read from the file
   itself with :func:`read_svp` (``#SVP`` in ``.kmall``/``.kmwcd``, ``U`` in
   ``.all``/``.wcd``) or built from arrays. Below the deepest sample the profile
   is extended with the pressure gradient (0.017 m/s per m by default).
2. **Tracer** — :class:`RayTracer` resamples the profile into thin
   constant-speed layers (1 m by default) from the transducer depth downward.
   For a ray with Snell parameter ``p = sin(β) / c_tx`` each layer of thickness
   ``dz`` and speed ``c`` adds travel time ``dz / (c · cos θ)`` and horizontal
   distance ``dz · tan θ`` with ``sin θ = p · c``. Cumulative time, depth and
   horizontal distance per beam form a lookup table (:class:`BeamTable`), and a
   sample at one-way time ``t`` is placed by interpolating in it. With 1 m
   layers the result agrees with the analytic constant-gradient arc to a few
   centimetres over 2 km (see the tests).
3. **Convenience** — :func:`trace_ping` takes the per-beam fields of one ping
   (angle, start sample, sample count, sample rate, speed at the transducer,
   optional transmit tilt) and returns across-track, along-track and depth for
   every sample; :func:`straight_ray` gives the old geometry for comparison.

Conventions and limits (stated so nobody over-reads the output):

* **Launch angle.** ``p`` uses the sound speed **at the transducer** (the value
  the sounder used to steer the beam: ``soundVelocity_mPerSec`` in ``#MWC``,
  ``sound_speed`` in ``k``), not the profile's surface value. The beam pointing
  angle is taken as already referred to the vertical (roll-stabilised), as both
  datagrams document it. Positive = port, as elsewhere in this package.
* **Transmit tilt** (pitch steering, e.g. 3D scanning or yaw/pitch
  stabilisation) is combined with the across-track angle as two direction
  cosines: along = ``sin(tilt)``, across = ``sin(angle)``; the ray is traced in
  the vertical plane through that direction. This is the usual crossed-cone
  approximation; it ignores residual vessel pitch/roll at receive time and any
  transducer mounting angles.
* **Depths** are below the sea surface when ``tx_depth_m`` (transducer draft
  plus heave, if wanted) is given, otherwise below the transducer.
* One profile is used for the whole trace: no horizontal sound-speed gradients.
* Amplitudes are untouched; this is geometry only.

CLI (a quick check of how much ray tracing matters for one file)::

    mbes-wc-raytrace 0049_20220826_083211.kmwcd
    mbes-wc-raytrace line.wcd --svp-from line.all --tx-depth 6.5

Numpy + stdlib only.
"""
from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "SoundVelocityProfile",
    "RayTracer",
    "BeamTable",
    "RayPositions",
    "read_svp",
    "iter_svp",
    "straight_ray",
    "trace_ping",
    "main",
]

#: Sound-speed increase with depth from pressure alone, m/s per m (isothermal, isohaline water).
PRESSURE_GRADIENT_PER_M = 0.017

ArrayLike = Union[float, Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# 1. Sound-velocity profile.
# ---------------------------------------------------------------------------


@dataclass
class SoundVelocityProfile:
    """A sound-velocity profile: speed (m/s) against depth below the surface (m).

    Samples are sorted by depth and duplicate depths are dropped on creation.
    ``time_unix_s`` / ``latitude_deg`` / ``longitude_deg`` are whatever the
    datagram recorded for the cast (``None`` when unknown).
    """

    depth_m: np.ndarray
    speed_m_s: np.ndarray
    time_unix_s: Optional[float] = None
    latitude_deg: Optional[float] = None
    longitude_deg: Optional[float] = None
    source: str = ""

    def __post_init__(self) -> None:
        z = np.asarray(self.depth_m, dtype=float).ravel()
        c = np.asarray(self.speed_m_s, dtype=float).ravel()
        if z.shape != c.shape:
            raise ValueError("depth_m and speed_m_s must have the same length")
        ok = np.isfinite(z) & np.isfinite(c) & (c > 1300.0) & (c < 1800.0)
        z, c = z[ok], c[ok]
        if z.size < 1:
            raise ValueError("sound-velocity profile has no valid samples (1300-1800 m/s)")
        order = np.argsort(z, kind="stable")
        z, c = z[order], c[order]
        keep = np.concatenate([[True], np.diff(z) > 0])
        self.depth_m, self.speed_m_s = z[keep], c[keep]

    def __len__(self) -> int:
        return int(self.depth_m.size)

    def speed_at(self, depth_m: ArrayLike, gradient_below: float = PRESSURE_GRADIENT_PER_M) -> np.ndarray:
        """Speed at ``depth_m``: linear between samples, constant above the first,
        and extended below the last with ``gradient_below`` (m/s per m)."""
        z = np.asarray(depth_m, dtype=float)
        c = np.interp(z, self.depth_m, self.speed_m_s)
        below = z > self.depth_m[-1]
        if np.any(below):
            c = np.where(below, self.speed_m_s[-1] + gradient_below * (z - self.depth_m[-1]), c)
        return c

    def harmonic_mean_speed(self, depth_m: float, from_depth_m: float = 0.0, dz: float = 1.0) -> float:
        """Harmonic-mean speed between two depths: the speed that converts vertical
        travel time to distance (``distance / time``)."""
        if depth_m <= from_depth_m:
            return float(self.speed_at(from_depth_m))
        n = max(int(np.ceil((depth_m - from_depth_m) / dz)), 1)
        edges = np.linspace(from_depth_m, depth_m, n + 1)
        mid = 0.5 * (edges[:-1] + edges[1:])
        return float((depth_m - from_depth_m) / np.sum(np.diff(edges) / self.speed_at(mid)))


def _iter_svp_kmall(path: Path) -> Iterator[SoundVelocityProfile]:
    """``#SVP`` datagrams of a .kmall / .kmwcd file."""
    size = path.stat().st_size
    with path.open("rb") as fid:
        offset = 0
        while offset + 20 <= size:
            fid.seek(offset)
            head = fid.read(20)
            if len(head) < 20:
                break
            n, typ = struct.unpack_from("<I4s", head)
            if n < 20 or typ[:1] != b"#" or offset + n > size:
                break
            if typ == b"#SVP":
                body = fid.read(n - 20)
                # numBytesCmnPart u16, numSamples u16, sensorFormat 4s, time_sec u32, latitude f64, longitude f64
                nb, ns, _fmt, tsec, lat, lon = struct.unpack_from("<HH4sIdd", body, 0)
                start = nb if nb >= 28 else 28
                pts = [struct.unpack_from("<ff", body, start + 20 * i) for i in range(ns) if start + 20 * i + 8 <= len(body)]
                if pts:
                    arr = np.array(pts, dtype=float)
                    try:
                        yield SoundVelocityProfile(
                            arr[:, 0], arr[:, 1], time_unix_s=float(tsec),
                            latitude_deg=lat if abs(lat) <= 90 else None,
                            longitude_deg=lon if abs(lon) <= 180 else None,
                            source=f"{path.name} #SVP",
                        )
                    except ValueError:
                        pass
            offset += n


def _iter_svp_all(path: Path) -> Iterator[SoundVelocityProfile]:
    """``U`` (sound speed profile) datagrams of a .all / .wcd file."""
    import datetime as _dt

    size = path.stat().st_size
    with path.open("rb") as fid:
        offset = 0
        while offset + 6 <= size:
            fid.seek(offset)
            head = fid.read(6)
            if len(head) < 6:
                break
            n = struct.unpack_from("<I", head)[0]
            if head[4] != 0x02 or n < 16 or n > 8_000_000 or offset + 4 + n > size:
                break
            if head[5] == 0x55:
                body = head[4:] + fid.read(n - 2)  # from STX
                # STX, type, model u16, date u32, time u32, counter u16, serial u16,
                # profile date u32, profile time (s) u32, N u16, depth resolution (cm) u16, N x (depth u32, speed dm/s u32)
                pdate, ptime, ns, res_cm = struct.unpack_from("<IIHH", body, 16)
                pts = [struct.unpack_from("<II", body, 28 + 8 * i) for i in range(ns) if 28 + 8 * i + 8 <= len(body)]
                if pts:
                    arr = np.array(pts, dtype=float)
                    t = None
                    try:
                        t = _dt.datetime(pdate // 10000, pdate // 100 % 100, pdate % 100, tzinfo=_dt.timezone.utc).timestamp() + ptime
                    except ValueError:
                        pass
                    try:
                        yield SoundVelocityProfile(arr[:, 0] * res_cm / 100.0, arr[:, 1] / 10.0, time_unix_s=t, source=f"{path.name} U")
                    except ValueError:
                        pass
            offset += 4 + n


def iter_svp(path: Union[str, Path]) -> Iterator[SoundVelocityProfile]:
    """Every sound-velocity profile recorded in a Kongsberg file, in file order."""
    path = Path(path)
    if path.suffix.lower() in (".kmall", ".kmwcd"):
        yield from _iter_svp_kmall(path)
    elif path.suffix.lower() in (".all", ".wcd"):
        yield from _iter_svp_all(path)
    else:
        raise ValueError(f"unsupported file type for a sound-velocity profile: {path.suffix}")


def read_svp(path: Union[str, Path], which: int = -1) -> Optional[SoundVelocityProfile]:
    """The sound-velocity profile of a file (``which`` = -1: the last one recorded,
    i.e. the one in use at the end of the file; 0: the first). If the file holds
    none, the same-stem companion (``.kmall`` for ``.kmwcd``, ``.all`` for
    ``.wcd``, and the reverse) is tried. Returns ``None`` when there is none."""
    path = Path(path)
    companions = {".kmwcd": ".kmall", ".kmall": ".kmwcd", ".wcd": ".all", ".all": ".wcd"}
    candidates = [path]
    other = companions.get(path.suffix.lower())
    if other is not None and path.with_suffix(other).exists():
        candidates.append(path.with_suffix(other))
    for cand in candidates:
        profiles = list(iter_svp(cand))
        if profiles:
            return profiles[which]
    return None


# ---------------------------------------------------------------------------
# 2. Tracer.
# ---------------------------------------------------------------------------


@dataclass
class RayPositions:
    """Sample positions for one ping. All arrays are ``(n_beams, n_samples)``;
    NaN where a sample lies beyond the traced depth or past a turning point.

    ``across_m`` is positive to port, ``along_m`` positive ahead of the
    transducer, ``depth_m`` positive down (below the surface if the tracer was
    given the transducer depth, otherwise below the transducer).
    """

    across_m: np.ndarray
    along_m: np.ndarray
    depth_m: np.ndarray
    horizontal_m: np.ndarray


@dataclass
class BeamTable:
    """Cumulative one-way travel time, depth and horizontal distance per beam.

    ``time_s`` and ``horizontal_m`` are ``(n_beams, n_layers + 1)``; ``depth_m``
    is the shared ``(n_layers + 1,)`` depth of the layer boundaries. Entries
    past a turning point are NaN.
    """

    time_s: np.ndarray
    horizontal_m: np.ndarray
    depth_m: np.ndarray
    cos_across: np.ndarray  # unit horizontal direction of each beam: across (port) component
    cos_along: np.ndarray   # ... along (ahead) component

    def locate(self, one_way_time_s: np.ndarray) -> RayPositions:
        """Place samples given their one-way travel time, ``(n_beams, n_samples)``
        (or ``(n_samples,)`` shared by every beam)."""
        t = np.asarray(one_way_time_s, dtype=float)
        nb = self.time_s.shape[0]
        if t.ndim == 1:
            t = np.broadcast_to(t, (nb, t.size))
        if t.shape[0] != nb:
            raise ValueError(f"one_way_time_s has {t.shape[0]} beams, the table has {nb}")
        depth = np.full(t.shape, np.nan)
        horiz = np.full(t.shape, np.nan)
        for b in range(nb):
            tb = self.time_s[b]
            n = int(np.count_nonzero(np.isfinite(tb)))
            if n < 2:
                continue
            tt = t[b]
            ok = np.isfinite(tt) & (tt >= tb[0]) & (tt <= tb[n - 1])
            if not ok.any():
                continue
            depth[b, ok] = np.interp(tt[ok], tb[:n], self.depth_m[:n])
            horiz[b, ok] = np.interp(tt[ok], tb[:n], self.horizontal_m[b, :n])
        return RayPositions(
            across_m=horiz * self.cos_across[:, None],
            along_m=horiz * self.cos_along[:, None],
            depth_m=depth,
            horizontal_m=horiz,
        )


class RayTracer:
    """Layered (constant speed per thin layer) ray tracer for one profile.

    Parameters
    ----------
    svp : the sound-velocity profile.
    tx_depth_m : depth of the transducer below the surface (draft, plus heave if
        you track it). The trace starts here; returned depths are below the
        surface. Default 0.
    max_depth_m : how deep to trace. Default: the profile's deepest sample, but
        at least 100 m below the transducer.
    dz_m : layer thickness. 1 m keeps the error at the centimetre level.
    gradient_below : m/s per m used to extend the profile below its last sample.
    """

    def __init__(
        self,
        svp: SoundVelocityProfile,
        tx_depth_m: float = 0.0,
        max_depth_m: Optional[float] = None,
        dz_m: float = 1.0,
        gradient_below: float = PRESSURE_GRADIENT_PER_M,
    ) -> None:
        if dz_m <= 0:
            raise ValueError("dz_m must be positive")
        self.svp = svp
        self.tx_depth_m = float(tx_depth_m)
        if max_depth_m is None:
            max_depth_m = max(float(svp.depth_m[-1]), self.tx_depth_m + 100.0)
        if max_depth_m <= self.tx_depth_m:
            raise ValueError("max_depth_m must be below the transducer")
        n = int(np.ceil((max_depth_m - self.tx_depth_m) / dz_m))
        self.edges_m = self.tx_depth_m + dz_m * np.arange(n + 1)
        self.dz_m = float(dz_m)
        self.layer_speed_m_s = svp.speed_at(0.5 * (self.edges_m[:-1] + self.edges_m[1:]), gradient_below)
        self.speed_at_tx_m_s = float(svp.speed_at(self.tx_depth_m, gradient_below))

    def table(
        self,
        beam_angle_deg: ArrayLike,
        c_tx_m_s: Optional[float] = None,
        tilt_deg: ArrayLike = 0.0,
    ) -> BeamTable:
        """Travel-time table for a set of beams.

        ``beam_angle_deg`` — pointing angle re vertical in the across-track
        plane (positive = port). ``tilt_deg`` — transmit tilt (positive =
        ahead), scalar or one per beam. ``c_tx_m_s`` — sound speed at the
        transducer used to steer the beams (default: the profile's value at the
        transducer depth).
        """
        ang = np.radians(np.atleast_1d(np.asarray(beam_angle_deg, dtype=float)))
        tilt = np.radians(np.broadcast_to(np.asarray(tilt_deg, dtype=float), ang.shape))
        c0 = self.speed_at_tx_m_s if c_tx_m_s is None else float(c_tx_m_s)
        ca, cx = np.sin(tilt), np.sin(ang)          # direction cosines: along, across
        sin_beta = np.hypot(ca, cx)                 # sine of the launch angle from vertical
        with np.errstate(invalid="ignore", divide="ignore"):
            ux = np.where(sin_beta > 0, cx / sin_beta, 0.0)
            ua = np.where(sin_beta > 0, ca / sin_beta, 0.0)
        p = np.where(sin_beta < 1.0, sin_beta / c0, np.nan)   # Snell parameter (s/m)
        s = p[:, None] * self.layer_speed_m_s[None, :]        # sin(theta) in each layer
        with np.errstate(invalid="ignore", divide="ignore"):
            cos_t = np.sqrt(1.0 - s * s)                      # NaN once the ray turns (s >= 1)
            cos_t = np.where(cos_t > 1e-6, cos_t, np.nan)
            dt = self.dz_m / (self.layer_speed_m_s[None, :] * cos_t)
            dx = self.dz_m * s / cos_t
        # cumulative sums stop (stay NaN) at the first turning layer
        time = np.concatenate([np.zeros((ang.size, 1)), np.cumsum(dt, axis=1)], axis=1)
        horiz = np.concatenate([np.zeros((ang.size, 1)), np.cumsum(dx, axis=1)], axis=1)
        return BeamTable(time_s=time, horizontal_m=horiz, depth_m=self.edges_m, cos_across=ux, cos_along=ua)

    def trace(
        self,
        beam_angle_deg: ArrayLike,
        one_way_time_s: np.ndarray,
        c_tx_m_s: Optional[float] = None,
        tilt_deg: ArrayLike = 0.0,
    ) -> RayPositions:
        """Positions of samples at ``one_way_time_s`` along each beam."""
        return self.table(beam_angle_deg, c_tx_m_s, tilt_deg).locate(one_way_time_s)


def straight_ray(
    beam_angle_deg: ArrayLike,
    one_way_time_s: np.ndarray,
    c_m_s: float,
    tilt_deg: ArrayLike = 0.0,
    tx_depth_m: float = 0.0,
) -> RayPositions:
    """Straight-ray positions with one sound speed (the geometry the other
    water-column modules use), with the same conventions as :class:`RayTracer`."""
    ang = np.radians(np.atleast_1d(np.asarray(beam_angle_deg, dtype=float)))
    tilt = np.radians(np.broadcast_to(np.asarray(tilt_deg, dtype=float), ang.shape))
    t = np.asarray(one_way_time_s, dtype=float)
    if t.ndim == 1:
        t = np.broadcast_to(t, (ang.size, t.size))
    r = c_m_s * t
    ca, cx = np.sin(tilt), np.sin(ang)
    with np.errstate(invalid="ignore"):
        cd = np.sqrt(1.0 - ca * ca - cx * cx)
    across, along = r * cx[:, None], r * ca[:, None]
    return RayPositions(across_m=across, along_m=along, depth_m=tx_depth_m + r * cd[:, None], horizontal_m=np.hypot(across, along))


# ---------------------------------------------------------------------------
# 3. Convenience for one ping.
# ---------------------------------------------------------------------------


def sample_times(
    start_sample: ArrayLike,
    n_samples: int,
    sample_freq_hz: float,
) -> np.ndarray:
    """One-way travel time of every sample, ``(n_beams, n_samples)``:
    ``(start + k) / (2 · fs)`` (two-way sample index over twice the sample rate)."""
    st = np.atleast_1d(np.asarray(start_sample, dtype=float))
    return (st[:, None] + np.arange(int(n_samples))[None, :]) / (2.0 * float(sample_freq_hz))


def trace_ping(
    tracer: RayTracer,
    beam_angle_deg: ArrayLike,
    start_sample: ArrayLike,
    n_samples: int,
    sample_freq_hz: float,
    c_tx_m_s: Optional[float] = None,
    tilt_deg: ArrayLike = 0.0,
) -> RayPositions:
    """Ray-traced positions for every sample of one ping.

    Pass the per-beam fields straight from the datagram: for ``#MWC``
    ``beam_point_angle_re_vertical_deg``, ``start_range_sample_num``, the widest
    ``num_sample_data``, ``sample_freq_hz`` and ``sound_velocity_m_s``; for ``k``
    the equivalent fields. ``tilt_deg`` may be the per-beam transmit-sector tilt.
    """
    t = sample_times(start_sample, n_samples, sample_freq_hz)
    return tracer.trace(beam_angle_deg, t, c_tx_m_s=c_tx_m_s, tilt_deg=tilt_deg)


# ---------------------------------------------------------------------------
# CLI: how much does ray tracing move the samples of this file?
# ---------------------------------------------------------------------------


def _first_ping(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """(angles, start samples, detected samples, fs, c) of the first usable ping."""
    if path.suffix.lower() in (".kmwcd", ".kmall"):
        from mbes_tools.kmwcd import iter_mwc_datagrams

        for d in iter_mwc_datagrams(path):
            if d.beams:
                return (
                    np.array([b.beam_point_angle_re_vertical_deg for b in d.beams], float),
                    np.array([b.start_range_sample_num for b in d.beams], float),
                    np.array([b.detected_range_samples for b in d.beams], float),
                    float(d.sample_freq_hz),
                    float(d.sound_velocity_m_s),
                )
    else:
        from mbes_tools.wcd import iter_water_column_datagrams

        for d in iter_water_column_datagrams(path):
            if d.beams:
                return (
                    np.array([b.pointing_angle_deg for b in d.beams], float),
                    np.array([b.start_range_sample for b in d.beams], float),
                    np.array([b.detected_range_samples for b in d.beams], float),
                    float(d.sample_frequency_hz),
                    float(d.sound_speed_m_s),
                )
    raise RuntimeError(f"no water-column ping found in {path}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        prog="mbes-wc-raytrace",
        description="Compare straight-ray and ray-traced positions at the bottom detection of the first water-column ping.",
    )
    ap.add_argument("file", type=Path, help=".kmwcd / .kmall / .wcd / .all with water column")
    ap.add_argument("--svp-from", type=Path, default=None, help="file to read the sound-velocity profile from (default: the file or its companion)")
    ap.add_argument("--tx-depth", type=float, default=0.0, help="transducer depth below the surface, m (default 0)")
    ap.add_argument("--dz", type=float, default=1.0, help="layer thickness, m (default 1)")
    args = ap.parse_args(argv)

    svp = read_svp(args.svp_from or args.file)
    if svp is None:
        raise SystemExit(f"no sound-velocity profile found in {args.svp_from or args.file}")
    ang, start, det, fs, c = _first_ping(args.file)
    ok = det > 0
    if not ok.any():
        raise SystemExit("first ping has no bottom detections")
    t = (start + det) / (2.0 * fs)
    zmax = float(np.nanmax(c * t[ok])) * 1.1 + args.tx_depth
    tracer = RayTracer(svp, tx_depth_m=args.tx_depth, max_depth_m=max(zmax, svp.depth_m[-1]), dz_m=args.dz)
    traced = tracer.trace(ang, t[:, None], c_tx_m_s=c)
    straight = straight_ray(ang, t[:, None], c, tx_depth_m=args.tx_depth)
    print(f"profile: {len(svp)} samples, 0-{svp.depth_m[-1]:.0f} m, {svp.speed_m_s.min():.1f}-{svp.speed_m_s.max():.1f} m/s ({svp.source})")
    zmed = float(np.nanmedian(traced.depth_m[ok, 0]))
    print(f"ping: {ang.size} beams, speed at transducer {c:.1f} m/s, harmonic mean from the transducer to {zmed:.0f} m "
          f"{svp.harmonic_mean_speed(zmed, from_depth_m=args.tx_depth):.1f} m/s")
    print(f"{'angle':>7} {'straight z':>11} {'traced z':>9} {'dz':>7} {'straight x':>11} {'traced x':>9} {'dx':>7}   (bottom detection, m)")
    order = np.argsort(ang)
    for i in order[np.linspace(0, ang.size - 1, 11).astype(int)]:
        if not ok[i]:
            continue
        sz, tz = straight.depth_m[i, 0], traced.depth_m[i, 0]
        sx, tx = straight.across_m[i, 0], traced.across_m[i, 0]
        print(f"{ang[i]:7.1f} {sz:11.1f} {tz:9.1f} {tz - sz:7.1f} {sx:11.1f} {tx:9.1f} {tx - sx:7.1f}")


if __name__ == "__main__":  # pragma: no cover
    main()
