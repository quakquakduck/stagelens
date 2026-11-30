"""Tests for scripts/measure_power.py with a fake /sys/class/power_supply."""
import importlib.util
import json
import math
from pathlib import Path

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


def test_power_now_in_watts(tmp_path):
    bat = _supply(tmp_path, "BAT1", type="Battery", power_now=12_500_000)
    assert mp.find_battery(tmp_path) == bat
    assert mp.read_power_w(bat) == 12.5


def test_fallback_current_times_voltage(tmp_path):
    bat = _supply(tmp_path, "BAT1", type="Battery", current_now=1_000_000, voltage_now=12_000_000)
    assert math.isclose(mp.read_power_w(bat), 12.0)


def test_missing_readings_give_nan(tmp_path):
    bat = _supply(tmp_path, "BAT1", type="Battery", voltage_now=12_000_000)
    assert math.isnan(mp.read_power_w(bat))
    assert mp.find_battery(tmp_path / "nope") is None


def test_ac_detection(tmp_path):
    _supply(tmp_path, "BAT1", type="Battery", power_now=0)
    ac = _supply(tmp_path, "ACAD", type="Mains", online=1)
    assert mp.on_ac(tmp_path)
    (ac / "online").write_text("0\n")
    assert not mp.on_ac(tmp_path)


def test_refuses_on_ac_without_dry_run(tmp_path):
    _supply(tmp_path, "BAT1", type="Battery", power_now=0)
    _supply(tmp_path, "ACAD", type="Mains", online=1)
    assert mp.main(["--ps-root", str(tmp_path), "--phases", "idle"]) == 2


def test_dry_run_idle_only_writes_summary(tmp_path, capsys):
    _supply(tmp_path / "ps", "BAT1", type="Battery", power_now=8_000_000)
    _supply(tmp_path / "ps", "ACAD", type="Mains", online=1)
    out = tmp_path / "out"
    rc = mp.main(["--ps-root", str(tmp_path / "ps"), "--phases", "idle", "--idle", "0.5",
                  "--hz", "20", "--dry-run", "--out-dir", str(out)])
    assert rc == 0
    data = json.loads((out / "summary.json").read_text())
    assert data["valid"] is False and data["on_ac"] is True
    idle = data["phases"][0]
    assert idle["n_samples"] >= 3 and math.isclose(idle["mean_w"], 8.0)
    assert "on AC: readings invalid" in capsys.readouterr().out


def test_summarize_delta_and_energy_per_frame():
    rows = mp.summarize([
        {"name": "idle", "duration_s": 10.0, "mean_w": 10.0, "frames": None},
        {"name": "hailo", "duration_s": 40.0, "mean_w": 25.0, "frames": 1800},
    ])
    assert rows[0]["delta_w"] == 0 and rows[0]["j_per_frame"] is None
    assert rows[1]["delta_w"] == 15.0
    assert math.isclose(rows[1]["j_per_frame"], 25.0 * 40 / 1800)
    assert math.isclose(rows[1]["j_per_frame_over_idle"], 15.0 * 40 / 1800)
    assert "| hailo |" in mp.markdown(rows)


def test_frames_from_benchmark_summary(tmp_path):
    p = tmp_path / "x_summary.json"
    p.write_text(json.dumps({"runs": {"full": {"frames": 100, "measured_frames": 90}}}))
    assert mp.frames_from_summary(p) == 100
    assert mp.frames_from_summary(tmp_path / "missing.json") is None
