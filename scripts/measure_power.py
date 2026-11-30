"""Whole-laptop power during idle / CPU benchmark / Hailo (UGen300) benchmark.

Samples the battery discharge power from sysfs (~5 Hz) while three phases run:

  1. idle      nothing running, N seconds (baseline)
  2. cpu       scripts/benchmark.py --backend cpu   (subprocess)
  3. hailo     scripts/benchmark.py --backend hailo (subprocess)

WHOLE LAPTOP, NOT THE HAILO CHIP: the number is the battery's discharge power
(CPU, screen, USB stick, fans ...). The chip's own sensor is not usable here:
`hailortcli measure-power` fails on the UGen300 USB stick with
HAILO_OPEN_FILE_FAILURE(13). Compare phases with each other, not with datasheets.

Validity: the battery only reports the laptop's draw while DISCHARGING. Before,
during (every sample) and after each phase the script checks every
/sys/class/power_supply entry: any non-battery supply (Mains, USB, USB_C, USB_PD,
Wireless ...) with online=1, or a battery status other than "Discharging"
(Charging, Full, Not charging ...), marks the run invalid. A run that starts on
battery and gets plugged in mid-way is therefore invalid, too. Without --dry-run
the script refuses to start on AC (exit 2) and exits 3 if the run became invalid.

Per phase it reports:
  mean_w / delta_w      mean W over the whole phase window (includes subprocess
                        start-up, model/HEF load, teardown), and minus idle W
  steady_w              mean W over the benchmark's measured loop only: the last
                        measured_frames / fps seconds of the phase (fps and
                        measured_frames come from the benchmark summary JSON,
                        i.e. after warm-up; a short teardown is included)
  j_per_frame           steady_w / fps         (steady state, whole laptop)
  j_per_frame_over_idle (steady_w - idle W) / fps
  e2e_j_per_frame       mean_w x duration / frames (end to end, incl. model load)
A failed benchmark (non-zero exit) gets no frames, makes the run invalid and the
script exit 1. Each benchmark writes into a fresh temp directory under --out-dir,
so a failed run can never pick up an older summary JSON.

Usage (charger unplugged, other apps closed, screen brightness fixed):
    python scripts/measure_power.py --idle 60 --input samples/clip_A_1m54.mp4 --max-frames 1800
Smoke test on AC (runs everything, reports invalid, exit 0):
    python scripts/measure_power.py --dry-run --idle 5 --max-frames 100
Outputs: out/power/summary.json (strict JSON, null for missing values) and a
Markdown table on stdout.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PS_ROOT = Path("/sys/class/power_supply")
PHASES = ("idle", "cpu", "hailo")
CAVEAT = ("Whole-laptop battery power (not the Hailo chip). J/frame = steady-state W / fps "
          "from the benchmark JSON; e2e J/frame includes model load.")


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_str(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _supplies(ps_root: Path) -> list[Path]:
    try:
        return sorted(d for d in ps_root.iterdir())
    except OSError:
        return []


def _has_reading(d: Path) -> bool:
    return _read_int(d / "power_now") is not None or (
        _read_int(d / "current_now") is not None and _read_int(d / "voltage_now") is not None)


def find_battery(ps_root: Path = PS_ROOT) -> Path | None:
    """System battery: type Battery, scope not Device (skips mice/headsets),
    preferring one with a readable power_now or current_now+voltage_now."""
    cands = [d for d in _supplies(ps_root)
             if _read_str(d / "type") == "Battery" and _read_str(d / "scope") != "Device"]
    for d in cands:
        if _has_reading(d):
            return d
    return cands[0] if cands else None


def invalid_reasons(ps_root: Path = PS_ROOT, bat: Path | None = None) -> list[str]:
    """Why readings would not be the laptop's discharge power ([] = fine).

    Any non-battery system supply (Mains, USB, USB_C, USB_PD, Wireless ...) with
    online=1, or a battery status other than Discharging."""
    reasons = []
    for d in _supplies(ps_root):
        t = _read_str(d / "type")
        if t is None or t == "Battery" or _read_str(d / "scope") == "Device":
            continue
        if _read_int(d / "online") == 1:
            reasons.append(f"{d.name} ({t}) online")
    if bat is None:
        reasons.append("no battery found")
    else:
        st = _read_str(bat / "status")
        if st != "Discharging":
            reasons.append(f"{bat.name} status {st!r}")
    return reasons


def on_ac(ps_root: Path = PS_ROOT) -> bool:
    """True if any non-battery system supply reports online=1."""
    return any(_read_str(d / "type") not in (None, "Battery") and _read_str(d / "scope") != "Device"
               and _read_int(d / "online") == 1 for d in _supplies(ps_root))


def read_power_w(bat: Path) -> float:
    """Battery power in W: power_now (uW), else current_now (uA) x voltage_now (uV).

    Magnitude only (drivers differ in sign); it means discharge power only while
    invalid_reasons() is empty, which the Sampler checks on every sample."""
    p = _read_int(bat / "power_now")
    if p is not None:
        return abs(p) / 1e6
    i = _read_int(bat / "current_now")
    v = _read_int(bat / "voltage_now")
    if i is not None and v is not None:
        return abs(i) * v / 1e12
    return math.nan


class Sampler:
    """Background thread: (t, W) samples at `hz`, plus power-state checks on every sample."""

    def __init__(self, bat: Path | None, hz: float = 5.0, ps_root: Path = PS_ROOT):
        if not hz > 0:
            raise ValueError("hz must be > 0")
        self.bat = bat
        self.ps_root = ps_root
        self.period = 1.0 / hz
        self.samples: list[tuple[float, float]] = []
        self.reasons: set[str] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set():
            self.reasons.update(invalid_reasons(self.ps_root, self.bat))
            w = read_power_w(self.bat) if self.bat else math.nan
            self.samples.append((time.monotonic(), w))
            # never schedule in the past: a stalled read must not cause a catch-up burst
            nxt = max(nxt + self.period, time.monotonic())
            self._stop.wait(max(0.0, nxt - time.monotonic()))

    def __enter__(self) -> "Sampler":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()


def mean_w(samples: list[tuple[float, float]]) -> float:
    vals = [w for _, w in samples if not math.isnan(w)]
    return sum(vals) / len(vals) if vals else math.nan


def tail_mean_w(samples: list[tuple[float, float]], t_end: float, seconds: float | None) -> float:
    """Mean W over samples in [t_end - seconds, t_end] (NaN if none / unknown window)."""
    if not seconds or seconds <= 0:
        return math.nan
    return mean_w([(t, w) for t, w in samples if t >= t_end - seconds])


def bench_run(path: Path, pipeline: str = "full") -> dict | None:
    """The run dict of a scripts/benchmark.py summary JSON (frames, measured_frames, fps)."""
    try:
        run = json.loads(Path(path).read_text(encoding="utf-8"))["runs"][pipeline]
        return run if isinstance(run, dict) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def frames_from_summary(path: Path, pipeline: str = "full") -> int | None:
    """Processed frame count from a scripts/benchmark.py summary JSON."""
    run = bench_run(path, pipeline)
    try:
        return int(run["frames"]) if run else None
    except (KeyError, ValueError, TypeError):
        return None


def _num(x) -> float:
    return float(x) if isinstance(x, (int, float)) else math.nan


def summarize(phases: list[dict]) -> list[dict]:
    """Add delta over idle and J/frame to each phase dict.

    Each phase needs name, duration_s, mean_w, frames (None for idle) and
    optionally fps / steady_w. Steady state: j_per_frame = steady_w / fps,
    j_per_frame_over_idle = (steady_w - idle W) / fps. End to end:
    e2e_j_per_frame = mean_w x duration / frames."""
    idle = next((_num(p["mean_w"]) for p in phases if p["name"] == "idle"), math.nan)
    out = []
    for p in phases:
        q = dict(p)
        mw = _num(p["mean_w"])
        q["delta_w"] = mw - idle
        f, fps, sw = p.get("frames"), _num(p.get("fps")), _num(p.get("steady_w"))
        q["e2e_j_per_frame"] = mw * p["duration_s"] / f if f else None
        if fps > 0 and not math.isnan(sw):
            q["j_per_frame"] = sw / fps
            q["j_per_frame_over_idle"] = (sw - idle) / fps
        else:
            q["j_per_frame"] = q["j_per_frame_over_idle"] = None
        out.append(q)
    return out


def _clean(x):
    """NaN/inf -> None so the JSON is strict (null)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def markdown(rows: list[dict], note: str = "") -> str:
    def fmt(x, spec):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)

    lines = ["| Phase | Duration s | Frames | FPS | Mean W | Δ over idle W | Steady W | "
             "J/frame | J/frame over idle | e2e J/frame |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['duration_s']:.1f} | {fmt(r.get('frames'), 'd')} | "
                     f"{fmt(r.get('fps'), '.1f')} | {fmt(r['mean_w'], '.2f')} | "
                     f"{fmt(r['delta_w'], '+.2f')} | {fmt(r.get('steady_w'), '.2f')} | "
                     f"{fmt(r['j_per_frame'], '.3f')} | {fmt(r['j_per_frame_over_idle'], '.3f')} | "
                     f"{fmt(r.get('e2e_j_per_frame'), '.3f')} |")
    lines += ["", CAVEAT]
    if note:
        lines += ["", note]
    return "\n".join(lines)


def run_phase(name: str, cmd: list[str] | None, idle_s: float, bat: Path | None,
              hz: float, ps_root: Path = PS_ROOT) -> tuple[dict, list[tuple[float, float]], set[str]]:
    reasons = set(invalid_reasons(ps_root, bat))  # before
    t0 = time.monotonic()
    with Sampler(bat, hz, ps_root) as s:
        if cmd is None:
            time.sleep(idle_s)
            rc = 0
        else:
            print(f"[{name}] {' '.join(cmd)}", file=sys.stderr)
            rc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL).returncode
        t_end = time.monotonic()
    reasons |= s.reasons | set(invalid_reasons(ps_root, bat))  # during + after
    return {"name": name, "duration_s": t_end - t0, "mean_w": mean_w(s.samples),
            "n_samples": len(s.samples), "returncode": rc, "t_end": t_end}, s.samples, reasons


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", "-i", default="samples/clip_A_1m54.mp4",
                    help="video (relative paths: current dir first, then repo root)")
    ap.add_argument("--max-frames", type=int, default=1800)
    ap.add_argument("--idle", type=float, default=60.0, help="idle baseline seconds (>= 0)")
    ap.add_argument("--hz", type=float, default=5.0, help="sampling rate (> 0)")
    ap.add_argument("--cooldown", type=float, default=10.0,
                    help="unsampled pause before each benchmark phase, seconds (fans settle)")
    ap.add_argument("--phases", default="idle,cpu,hailo", help="comma-separated subset of idle,cpu,hailo")
    ap.add_argument("--out-dir", default="out/power")
    ap.add_argument("--dry-run", action="store_true",
                    help="run even on AC / without a battery; readings are marked invalid, exit 0")
    ap.add_argument("--ps-root", default=str(PS_ROOT), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    names = [p.strip() for p in args.phases.split(",") if p.strip()]
    bad = [n for n in names if n not in PHASES]
    if bad or not names or len(set(names)) != len(names):
        ap.error(f"--phases must be distinct names from {','.join(PHASES)} (got {args.phases!r})")
    if not args.hz > 0:
        ap.error("--hz must be > 0")
    if args.idle < 0 or args.cooldown < 0:
        ap.error("--idle and --cooldown must be >= 0")

    inp = Path(args.input)
    if not inp.is_absolute():
        inp = (Path.cwd() / inp) if (Path.cwd() / inp).exists() else (ROOT / inp)

    ps_root = Path(args.ps_root)
    bat = find_battery(ps_root)
    start_reasons = invalid_reasons(ps_root, bat)
    if start_reasons:
        print("readings invalid: " + "; ".join(start_reasons)
              + " (unplug the charger and run on battery for a real measurement)", file=sys.stderr)
        if not args.dry_run:
            return 2

    out_dir = (ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phases, all_samples, reasons, failed = [], {}, set(start_reasons), []
    for i, name in enumerate(names):
        if name == "idle":
            row, samples, r = run_phase("idle", None, args.idle, bat, args.hz, ps_root)
            row.update(frames=None, fps=None, steady_w=row["mean_w"])
        else:
            if args.cooldown and i > 0:
                time.sleep(args.cooldown)
            # fresh directory per run: a failed benchmark can never reuse an old summary JSON
            run_dir = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=out_dir))
            tag = f"power_{name}"
            cmd = [sys.executable, "scripts/benchmark.py", "--backend", name, "--input", str(inp),
                   "--pipelines", "full", "--max-frames", str(args.max_frames), "--no-show",
                   "--out-dir", str(run_dir), "--tag", tag]
            row, samples, r = run_phase(name, cmd, 0, bat, args.hz, ps_root)
            run = bench_run(run_dir / f"{tag}_summary.json") if row["returncode"] == 0 else None
            if run is None:
                failed.append(name)
                print(f"error: {name} benchmark failed (exit {row['returncode']}); no frames", file=sys.stderr)
                row.update(frames=None, fps=None, measured_frames=None, steady_w=None)
            else:
                fps, mf = _num(run.get("fps")), run.get("measured_frames")
                win = mf / fps if isinstance(mf, (int, float)) and fps > 0 else None
                row.update(frames=run.get("frames"), measured_frames=mf, fps=run.get("fps"),
                           steady_s=win, steady_w=tail_mean_w(samples, row["t_end"], win))
            row["bench_dir"] = str(run_dir)
        reasons |= r
        row.pop("t_end", None)
        phases.append(row)
        all_samples[name] = samples

    rows = summarize(phases)
    valid = not reasons and not failed
    note_parts = []
    if reasons:
        note_parts.append("**readings invalid**: " + "; ".join(sorted(reasons)))
    if failed:
        note_parts.append("**benchmark failed**: " + ", ".join(failed))
    if not valid and args.dry_run:
        note_parts.append("(dry run)")
    note = " ".join(note_parts)
    result = {"valid": valid, "invalid_reasons": sorted(reasons), "failed_phases": failed,
              "on_ac": on_ac(ps_root), "battery": str(bat) if bat else None,
              "scope": "whole laptop battery discharge power, not the Hailo chip",
              "input": str(inp), "max_frames": args.max_frames, "phases": rows,
              "samples": {k: [[round(t - v[0][0], 3), w] for t, w in v] if v else []
                          for k, v in all_samples.items()}}
    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(_clean(result), indent=2, allow_nan=False), encoding="utf-8")
    print(markdown(rows, note))
    print(f"summary → {json_path}", file=sys.stderr)
    if failed:
        return 1
    if reasons and not args.dry_run:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
