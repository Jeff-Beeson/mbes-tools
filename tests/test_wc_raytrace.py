"""Tests for mbes_tools.wc_raytrace.

The tracer is checked against closed forms (isovelocity straight rays, the
constant-gradient circular arc), the profile readers against synthetic ``#SVP``
and ``U`` datagrams built here, and - when the committed fixtures carry a
profile - against those real files.
"""
import struct
from pathlib import Path

import numpy as np
import pytest

from mbes_tools import wc_raytrace as rt

FIX = Path(__file__).parent / "fixtures"


def _iso(c=1500.0, zmax=3000.0):
    return rt.SoundVelocityProfile([0.0, zmax], [c, c])


def test_profile_sorts_dedupes_and_rejects_bad_speeds():
    p = rt.SoundVelocityProfile([100, 0, 100, 50, 200], [1490, 1500, 1491, 1495, 9999])
    assert p.depth_m.tolist() == [0, 50, 100]
    assert p.speed_m_s.tolist() == [1500, 1495, 1490]
    with pytest.raises(ValueError):
        rt.SoundVelocityProfile([0, 10], [0, 0])


def test_speed_at_extends_with_pressure_gradient():
    p = rt.SoundVelocityProfile([10, 110], [1500, 1490])
    assert p.speed_at(0) == pytest.approx(1500)            # constant above the first sample
    assert p.speed_at(60) == pytest.approx(1495)
    assert p.speed_at(1110) == pytest.approx(1490 + 0.017 * 1000)


def test_harmonic_mean_speed():
    assert _iso(1480).harmonic_mean_speed(1000) == pytest.approx(1480)
    p = rt.SoundVelocityProfile([0, 1000, 1000.001, 2000], [1500, 1500, 1450, 1450])
    # two 1000 m slabs: 2000 / (1000/1500 + 1000/1450)
    assert p.harmonic_mean_speed(2000, dz=0.5) == pytest.approx(2000 / (1000 / 1500 + 1000 / 1450), rel=1e-5)


def test_isovelocity_matches_straight_rays():
    tr = rt.RayTracer(_iso(1500), max_depth_m=2500)
    ang = np.array([-60.0, -30.0, 0.0, 15.0, 45.0])
    t = np.linspace(0.05, 1.2, 40)
    a = tr.trace(ang, t)
    b = rt.straight_ray(ang, t, 1500.0)
    ok = np.isfinite(a.depth_m)
    assert ok.sum() > 150
    assert np.allclose(a.depth_m[ok], b.depth_m[ok], atol=1e-6)
    assert np.allclose(a.across_m[ok], b.across_m[ok], atol=1e-6)
    assert np.allclose(a.along_m[ok], 0.0)
    assert a.across_m[0, 5] < 0 < a.across_m[-1, 5]        # sign follows the angle (+ = port)


def test_constant_gradient_matches_analytic_arc():
    c0, g, zmax = 1500.0, -0.05, 2000.0                     # speed falls with depth: rays bend down
    tr = rt.RayTracer(rt.SoundVelocityProfile([0, zmax], [c0, c0 + g * zmax]), max_depth_m=zmax, dz_m=0.25)
    for theta0 in (5.0, 30.0, 55.0):
        tab = tr.table([theta0])
        z = tab.depth_m
        p = np.sin(np.radians(theta0)) / c0
        c = c0 + g * z
        cos0, cosz = np.cos(np.radians(theta0)), np.sqrt(1 - (p * c) ** 2)
        x_exact = (cos0 - cosz) / (p * g)
        t_exact = np.log((c / c0) * (1 + cos0) / (1 + cosz)) / g
        assert np.nanmax(np.abs(tab.horizontal_m[0] - x_exact)) < 0.05
        assert np.nanmax(np.abs(tab.time_s[0] - t_exact)) < 2e-5


def test_slow_deep_water_pulls_samples_shallower_and_inward():
    # steered with 1500 m/s at the transducer, but the column is 1480 m/s below 50 m
    svp = rt.SoundVelocityProfile([0, 50, 51, 3000], [1500, 1500, 1480, 1480])
    tr = rt.RayTracer(svp, max_depth_m=3000)
    t = np.array([[1.2]])
    traced = tr.trace([45.0], t, c_tx_m_s=1500.0)
    straight = rt.straight_ray([45.0], t, 1500.0)
    assert traced.horizontal_m[0, 0] < straight.horizontal_m[0, 0]      # refracted toward the vertical
    slant_traced = np.hypot(traced.horizontal_m[0, 0], traced.depth_m[0, 0])
    assert slant_traced == pytest.approx(1480 * 1.2, rel=0.002)          # path length follows the water's speed
    nadir = tr.trace([0.0], t, c_tx_m_s=1500.0)
    assert nadir.depth_m[0, 0] == pytest.approx(50 + 1480 * (1.2 - 50 / 1500), abs=1.5)


def test_tilt_splits_the_horizontal_range():
    tr = rt.RayTracer(_iso(1500), max_depth_m=2500)
    t = np.array([0.8])
    r = 1500 * 0.8
    pos = tr.trace([20.0, 0.0], t, tilt_deg=[8.0, -8.0])
    assert pos.along_m[0, 0] == pytest.approx(r * np.sin(np.radians(8)), abs=1e-6)
    assert pos.across_m[0, 0] == pytest.approx(r * np.sin(np.radians(20)), abs=1e-6)
    assert pos.depth_m[0, 0] == pytest.approx(r * np.sqrt(1 - np.sin(np.radians(8)) ** 2 - np.sin(np.radians(20)) ** 2), abs=1e-6)
    assert pos.along_m[1, 0] < 0 and pos.across_m[1, 0] == pytest.approx(0, abs=1e-9)


def test_tx_depth_offsets_the_start():
    tr = rt.RayTracer(_iso(1500), tx_depth_m=6.0, max_depth_m=500)
    assert tr.trace([0.0], np.array([0.1])).depth_m[0, 0] == pytest.approx(6.0 + 150.0)


def test_turning_ray_and_out_of_range_are_nan():
    # speed rising steeply with depth: a 70 deg ray turns back before 500 m
    tr = rt.RayTracer(rt.SoundVelocityProfile([0, 500], [1450, 1650]), max_depth_m=500)
    tab = tr.table([70.0])
    assert np.isnan(tab.time_s[0, -1]) and np.isfinite(tab.time_s[0, 1])
    pos = tr.trace([70.0, 0.0], np.array([0.01, 5.0]))
    assert np.isfinite(pos.depth_m[0, 0]) and np.isnan(pos.depth_m[0, 1])
    assert np.isnan(pos.depth_m[1, 1])                       # 5 s is far below the traced depth


def test_trace_ping_uses_start_sample_and_two_way_rate():
    tr = rt.RayTracer(_iso(1500), max_depth_m=1000)
    pos = rt.trace_ping(tr, [0.0, 0.0], [0, 100], 3, sample_freq_hz=750.0)
    # one-way time = (start + k) / (2 fs); depth = 1500 * that
    assert np.allclose(pos.depth_m[0], [0.0, 1.0, 2.0])
    assert np.allclose(pos.depth_m[1], [100.0, 101.0, 102.0])


def _kmall_svp(depths, speeds, lat=43.0, lon=-125.0):
    cmn = struct.pack("<HH4sIdd", 28, len(depths), b"S00\x00", 1_661_500_000, lat, lon)
    body = cmn + b"".join(struct.pack("<ffIff", d, c, 0, 5.0, 34.0) for d, c in zip(depths, speeds))
    n = 20 + len(body) + 4
    return struct.pack("<I4sBBHII", n, b"#SVP", 1, 0, 124, 1_661_500_000, 0) + body + struct.pack("<I", n)


def _all_svp(depths_cm, speeds_dm):
    body = struct.pack("<BBHIIHHIIHH", 0x02, 0x55, 302, 20210725, 0, 1, 100, 20210724, 3600, len(depths_cm), 1)
    body += b"".join(struct.pack("<II", d, c) for d, c in zip(depths_cm, speeds_dm)) + b"\x00\x03\x00\x00"
    return struct.pack("<I", len(body)) + body


def test_read_svp_kmall_synthetic(tmp_path):
    other = struct.pack("<I4sBBHII", 28, b"#SPO", 0, 0, 124, 0, 0) + b"\x00" * 4 + struct.pack("<I", 28)
    f = tmp_path / "x.kmall"
    f.write_bytes(other + _kmall_svp([0, 100, 2500], [1501.2, 1482.0, 1498.8]) + other)
    p = rt.read_svp(f)
    assert len(p) == 3 and p.depth_m[-1] == 2500
    assert p.speed_m_s[1] == pytest.approx(1482.0)
    assert p.latitude_deg == pytest.approx(43.0) and p.longitude_deg == pytest.approx(-125.0)


def test_read_svp_all_synthetic_and_companion(tmp_path):
    f = tmp_path / "line.all"
    f.write_bytes(_all_svp([0, 5000, 100000], [15000, 14900, 14850]))
    p = rt.read_svp(f)
    assert p.depth_m.tolist() == [0.0, 50.0, 1000.0]
    assert p.speed_m_s.tolist() == [1500.0, 1490.0, 1485.0]
    (tmp_path / "line.wcd").write_bytes(b"")
    assert len(rt.read_svp(tmp_path / "line.wcd")) == 3      # falls back to the same-stem .all
    assert rt.read_svp(tmp_path / "line.wcd", which=0) is not None


def test_read_svp_none_and_bad_suffix(tmp_path):
    f = tmp_path / "empty.kmall"
    f.write_bytes(b"")
    assert rt.read_svp(f) is None
    with pytest.raises(ValueError):
        list(rt.iter_svp(tmp_path / "x.s7k"))


@pytest.mark.parametrize("name", ["sample_tn447_em124.kmall", "sample_dpdk027.kmall", "sample_nautilus.all", "sample_equinox_em2040.all"])
def test_real_fixture_profiles_are_plausible(name):
    f = FIX / name
    if not f.exists():
        pytest.skip("fixture not present")
    p = rt.read_svp(f)
    if p is None:
        pytest.skip("fixture clip carries no sound-velocity profile")
    assert len(p) >= 2
    # SIS extends casts to ~12,000 m, where pressure alone takes the speed to ~1,675 m/s
    assert 1400 < p.speed_m_s.min() and p.speed_m_s.max() < 1700
    assert p.speed_m_s[p.depth_m < 1000].max() < 1560
    assert p.depth_m[0] >= 0 and np.all(np.diff(p.depth_m) > 0)


def test_cli_on_real_water_column_fixture(capsys):
    wc, nav = FIX / "sample_tn447_em124.kmwcd", FIX / "sample_tn447_em124.kmall"
    if not wc.exists() or rt.read_svp(wc) is None:
        pytest.skip("fixture has no profile")
    rt.main([str(wc)])
    out = capsys.readouterr().out
    assert "profile:" in out and "traced z" in out
