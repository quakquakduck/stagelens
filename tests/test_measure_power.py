"""Tests for scripts/measure_power.py with a fake /sys/class/power_supply."""
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "measure_power", Path(__file__).resolve().parents[1] / "scripts" / "measure_power.py")
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)


def _supply(root: Path, name: str, **files) -> Path:
    d = root / name
    d.mkdir(parents=True)
    for k, v in files.items():
        (d / k).write_text(f"{v}\n")
    return d


def _on_battery(root: Path, power_now=8_000_000) -> Path:
    _supply(root, "ACAD", type="Mains", online=0)
    return _supply(root, "BAT1", type="Battery", scope="System", status="Discharging", power_now=power_now)


def _strict_load(path: Path):
    def reject(c):
        raise ValueError(f"non-strict JSON constant {c}")
    return json.loads(path.read_text(), parse_constant=reject)


# --- battery selection / readings --------------------------------------------------------

def test_power_now_in_watts_and_battery_type_check(tmp_path):
    _supply(tmp_path, "ACAD", type="Mains", online=0, power_now=99_000_000)
    bat = _supply(tmp_path, "BAT1", type="Battery", power_now=12_500_000)
    assert mp.find_battery(tmp_path) == bat
    assert mp.read_power_w(bat) == 12.5


def test_find_battery_skips_device_scope_and_unreadable(tmp_path):
    _supply(tmp_path, "AAA_mouse", type="Battery", scope="Device", power_now=1_000_000)
    _supply(tmp_path, "BAT0", type="Battery", scope="System")  # no readings
    bat1 = _supply(tmp_path, "BAT1", type="Battery", power_now=5_000_000)
    assert mp.find_battery(tmp_path) == bat1


def test_fallback_current_times_voltage_and_power_now_precedence(tmp_path):
    bat = _supply(tmp_path, "BAT1", type="Battery", current_now=-1_000_000, voltage_now=12_000_000)
    assert math.isclose(mp.read_power_w(bat), 12.0)
    (bat / "power_now").write_text("7000000\n")
    assert mp.read_power_w(bat) == 7.0


def test_missing_readings_give_nan(tmp_path):
    bat = _supply(tmp_path, "BAT1", type="Battery", voltage_now=12_000_000)
    assert math.isnan(mp.read_power_w(bat))
    assert mp.find_battery(tmp_path / "nope") is None


# --- AC / charging detection --------------------------------------------------------------

def test_ac_detection_mains(tmp_path):
    _supply(tmp_path, "BAT1", type="Battery", power_now=0)
    ac = _supply(tmp_path, "ACAD", type="Mains", online=1)
    assert mp.on_ac(tmp_path)
    (ac / "online").write_text("0\n")
    assert not mp.on_ac(tmp_path)


@pytest.mark.parametrize("ptype", ["USB", "USB_C", "USB_PD", "Wireless"])
def test_usb_c_charger_counts_as_ac(tmp_path, ptype):
    bat = _on_battery(tmp_path)
    _supply(tmp_path, "ucsi-source-psy-1", type=ptype, online=1)
    assert mp.on_ac(tmp_path)
    assert any("online" in r for r in mp.invalid_reasons(tmp_path, bat))


def test_device_scope_supply_is_not_ac(tmp_path):
    bat = _on_battery(tmp_path)
    _supply(tmp_path, "hid-mouse", type="USB", scope="Device", online=1)
    assert mp.invalid_reasons(tmp_path, bat) == []


@pytest.mark.parametrize("status", ["Charging", "Full", "Not charging", "Unknown"])
def test_battery_status_other_than_discharging_is_invalid(tmp_path, status):
    bat = _on_battery(tmp_path)
    (bat / "status").write_text(status + "\n")
    assert mp.invalid_reasons(tmp_path, bat) == [f"BAT1 status {status!r}"]


def test_discharging_on_battery_is_valid(tmp_path):
    bat = _on_battery(tmp_path)
    assert mp.invalid_reasons(tmp_path, bat) == []
    assert "no battery found" in mp.invalid_reasons(tmp_path, None)


def test_refuses_on_ac_without_dry_run(tmp_path):
    _supply(tmp_path, "BAT1", type="Battery", power_now=0, status="Full")
    _supply(tmp_path, "ACAD", type="Mains", online=1)
    assert mp.main(["--ps-root", str(tmp_path), "--phases", "idle"]) == 2


def test_refuses_without_battery_unless_dry_run(tmp_path):
    (tmp_path / "ps").mkdir()
    assert mp.main(["--ps-root", str(tmp_path / "ps"), "--phases", "idle", "--idle", "0"]) == 2
    rc = mp.main(["--ps-root", str(tmp_path / "ps"), "--phases", "idle", "--idle", "0.1",
                  "--dry-run", "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    data = _strict_load(tmp_path / "out" / "summary.json")
    assert data["valid"] is False and "no battery found" in data["invalid_reasons"]
    assert data["phases"][0]["mean_w"] is None  # NaN -> null


def test_dry_run_idle_only_writes_strict_summary(tmp_path, capsys):
    _supply(tmp_path / "ps", "BAT1", type="Battery", power_now=8_000_000, status="Charging")
    _supply(tmp_path / "ps", "ACAD", type="Mains", online=1)
    out = tmp_path / "out"
    rc = mp.main(["--ps-root", str(tmp_path / "ps"), "--phases", "idle", "--idle", "0.5",
                  "--hz", "20", "--dry-run", "--out-dir", str(out)])
    assert rc == 0
    data = _strict_load(out / "summary.json")
    assert data["valid"] is False and data["on_ac"] is True
    idle = data["phases"][0]
    assert idle["n_samples"] >= 3 and math.isclose(idle["mean_w"], 8.0)
    text = capsys.readouterr().out
    assert "readings invalid" in text and "not the Hailo chip" in text


def test_plug_in_mid_phase_invalidates(tmp_path, monkeypatch):
    ps = tmp_path / "ps"
    bat = _on_battery(ps)
    real_sleep = mp.time.sleep

    def sleep_then_plug(s):
        real_sleep(0.15)
        (ps / "ACAD" / "online").write_text("1\n")
        (bat / "status").write_text("Charging\n")
        real_sleep(0.15)
        (ps / "ACAD" / "online").write_text("0\n")  # unplugged again before the end
        (bat / "status").write_text("Discharging\n")
        real_sleep(0.1)

    monkeypatch.setattr(mp.time, "sleep", sleep_then_plug)
    rc = mp.main(["--ps-root", str(ps), "--phases", "idle", "--idle", "1", "--hz", "50",
                  "--out-dir", str(tmp_path / "out")])
    assert rc == 3
    data = _strict_load(tmp_path / "out" / "summary.json")
    assert data["valid"] is False
    assert "ACAD (Mains) online" in data["invalid_reasons"]


def test_argument_validation(tmp_path):
    for bad in (["--hz", "0"], ["--hz", "-1"], ["--idle", "-1"], ["--phases", "idle,gpu"],
                ["--phases", "idle,cpu,idle"]):
        with pytest.raises(SystemExit):
            mp.main(["--ps-root", str(tmp_path), "--dry-run"] + bad)
    with pytest.raises(ValueError):
        mp.Sampler(None, hz=0)


# --- benchmark subprocess handling --------------------------------------------------------

def _fake_bench(frames=100, measured=90, fps=45.0, rc=0, write=True):
    calls = []

    def run(cmd, cwd=None, stdout=None):
        calls.append(cmd)
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        tag = cmd[cmd.index("--tag") + 1]
        if write:
            (out_dir / f"{tag}_summary.json").write_text(json.dumps(
                {"runs": {"full": {"frames": frames, "measured_frames": measured, "fps": fps}}}))
        return subprocess.CompletedProcess(cmd, rc)
    return run, calls


def test_benchmark_success_uses_fps_from_summary(tmp_path, monkeypatch):
    ps = tmp_path / "ps"
    _on_battery(ps, power_now=20_000_000)
    run, calls = _fake_bench(fps=40.0)
    monkeypatch.setattr(mp.subprocess, "run", run)
    out = tmp_path / "out"
    rc = mp.main(["--ps-root", str(ps), "--phases", "idle,hailo", "--idle", "0.2", "--hz", "50",
                  "--cooldown", "0", "--out-dir", str(out)])
    assert rc == 0
    data = _strict_load(out / "summary.json")
    assert data["valid"] is True
    h = data["phases"][1]
    assert h["frames"] == 100 and h["fps"] == 40.0
    assert math.isclose(h["j_per_frame"], 20.0 / 40.0)  # steady W / fps
    assert math.isclose(h["j_per_frame_over_idle"], 0.0)
    assert Path(h["bench_dir"]).parent == out and "--backend" in calls[0]


def test_failed_benchmark_never_reads_stale_summary(tmp_path, monkeypatch):
    ps = tmp_path / "ps"
    _on_battery(ps)
    out = tmp_path / "out"
    out.mkdir()
    (out / "power_cpu_summary.json").write_text(json.dumps({"runs": {"full": {"frames": 9999, "fps": 1.0}}}))
    run, _ = _fake_bench(rc=1, write=False)
    monkeypatch.setattr(mp.subprocess, "run", run)
    rc = mp.main(["--ps-root", str(ps), "--phases", "cpu", "--hz", "50", "--out-dir", str(out)])
    assert rc == 1
    data = _strict_load(out / "summary.json")
    assert data["valid"] is False and data["failed_phases"] == ["cpu"]
    assert data["phases"][0]["frames"] is None and data["phases"][0]["j_per_frame"] is None


def test_nonzero_exit_invalid_even_if_summary_written(tmp_path, monkeypatch):
    ps = tmp_path / "ps"
    _on_battery(ps)
    run, _ = _fake_bench(rc=1, write=True)
    monkeypatch.setattr(mp.subprocess, "run", run)
    rc = mp.main(["--ps-root", str(ps), "--phases", "cpu", "--hz", "50", "--out-dir", str(tmp_path / "o")])
    assert rc == 1
    assert _strict_load(tmp_path / "o" / "summary.json")["phases"][0]["frames"] is None


def test_each_run_gets_fresh_dir(tmp_path, monkeypatch):
    ps = tmp_path / "ps"
    _on_battery(ps)
    run, calls = _fake_bench()
    monkeypatch.setattr(mp.subprocess, "run", run)
    for _ in range(2):
        mp.main(["--ps-root", str(ps), "--phases", "cpu", "--hz", "50", "--out-dir", str(tmp_path / "o")])
    dirs = [c[c.index("--out-dir") + 1] for c in calls]
    assert len(set(dirs)) == 2


# --- summary math ---------------------------------------------------------------------------

def test_summarize_steady_and_e2e_energy_per_frame():
    rows = mp.summarize([
        {"name": "idle", "duration_s": 10.0, "mean_w": 10.0, "frames": None},
        {"name": "hailo", "duration_s": 40.0, "mean_w": 25.0, "frames": 1800, "fps": 60.0, "steady_w": 28.0},
        {"name": "cpu", "duration_s": 5.0, "mean_w": 30.0, "frames": 0, "fps": None, "steady_w": None},
    ])
    assert rows[0]["delta_w"] == 0 and rows[0]["j_per_frame"] is None
    h = rows[1]
    assert h["delta_w"] == 15.0
    assert math.isclose(h["j_per_frame"], 28.0 / 60.0)
    assert math.isclose(h["j_per_frame_over_idle"], 18.0 / 60.0)
    assert math.isclose(h["e2e_j_per_frame"], 25.0 * 40 / 1800)
    assert rows[2]["j_per_frame"] is None and rows[2]["e2e_j_per_frame"] is None
    md = mp.markdown(rows)
    assert "| hailo | 40.0 | 1800 | 60.0 | 25.00 | +15.00 | 28.00 | 0.467 | 0.300 | 0.556 |" in md
    assert "| cpu |" in md and "—" in md


def test_summarize_without_idle_gives_none_delta_in_json():
    rows = mp.summarize([{"name": "cpu", "duration_s": 1.0, "mean_w": 5.0, "frames": 10,
                          "fps": 10.0, "steady_w": 5.0}])
    s = json.dumps(mp._clean(rows), allow_nan=False)
    assert json.loads(s)[0]["delta_w"] is None and json.loads(s)[0]["j_per_frame_over_idle"] is None


def test_tail_mean_window():
    samples = [(0.0, 100.0), (1.0, 100.0), (2.0, 10.0), (3.0, 10.0)]
    assert mp.tail_mean_w(samples, 3.0, 1.5) == 10.0
    assert math.isnan(mp.tail_mean_w(samples, 3.0, None))


def test_frames_from_benchmark_summary(tmp_path):
    p = tmp_path / "x_summary.json"
    p.write_text(json.dumps({"runs": {"full": {"frames": 100, "measured_frames": 90}}}))
    assert mp.frames_from_summary(p) == 100
    assert mp.frames_from_summary(tmp_path / "missing.json") is None
    p.write_text("{corrupt")
    assert mp.frames_from_summary(p) is None


def test_help_states_whole_laptop_scope(capsys):
    with pytest.raises(SystemExit):
        mp.main(["--help"])
    h = capsys.readouterr().out
    assert "NOT THE HAILO CHIP" in h and "HAILO_OPEN_FILE_FAILURE(13)" in h and "steady" in h
