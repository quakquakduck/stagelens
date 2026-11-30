"""Whole-laptop power during idle / CPU benchmark / Hailo (UGen300) benchmark.

Samples the battery discharge power from sysfs (~5 Hz) while three phases run:

  1. idle      nothing running, N seconds (baseline)
  2. cpu       scripts/benchmark.py --backend cpu   (subprocess)
  3. hailo     scripts/benchmark.py --backend hailo (subprocess)

and reports per phase: mean W, delta over idle, and energy per frame
(frames taken from each benchmark's summary JSON).

The battery only reports discharge power when the charger is UNPLUGGED. On AC
the readings are not the laptop's power draw, so the script refuses to run
unless --dry-run is given (which only checks that everything works).

What this measures: the whole laptop (CPU, screen, USB stick, fans ...), not the
Hailo chip alone. Compare phases with each other, not with chip datasheets.
Energy per frame includes model loading and video decoding of each run.

Usage (charger unplugged, other apps closed, screen brightness fixed):
    python scripts/measure_power.py --idle 60 --input samples/clip_A_1m54.mp4 --max-frames 1800
Smoke test on AC:
    python scripts/measure_power.py --dry-run --idle 5 --max-frames 100
Outputs: out/power/summary.json (and a Markdown table on stdout).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PS_ROOT = Path("/sys/class/power_supply")


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def find_battery(ps_root: Path = PS_ROOT) -> Path | None:
    """First power supply of type Battery (BAT1 on this laptop)."""
    if not ps_root.is_dir():
        return None
    for d in sorted(ps_root.iterdir()):
        try:
            if (d / "type").read_text().strip() == "Battery":
                return d
        except OSError:
            continue
    return None


def on_ac(ps_root: Path = PS_ROOT) -> bool:
    """True if any mains supply (ACAD on this laptop) reports online=1."""
    if not ps_root.is_dir():
        return False
    for d in sorted(ps_root.iterdir()):
        try:
            if (d / "type").read_text().strip() == "Mains" and _read_int(d / "online") == 1:
                return True
        except OSError:
            continue
    return False


def read_power_w(bat: Path) -> float:
    """Battery power in W: power_now (uW), else current_now (uA) x voltage_now (uV)."""
    p = _read_int(bat / "power_now")
    if p is not None:
        return abs(p) / 1e6
    i = _read_int(bat / "current_now")
    v = _read_int(bat / "voltage_now")
    if i is not None and v is not None:
        return abs(i) * v / 1e12
    return math.nan


class Sampler:
    """Background thread that appends (t, W) samples at `hz` while running."""

    def __init__(self, bat: Path | None, hz: float = 5.0):
        self.bat = bat
        self.period = 1.0 / hz
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set():
            w = read_power_w(self.bat) if self.bat else math.nan
            self.samples.append((time.monotonic(), w))
            nxt += self.period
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


def frames_from_summary(path: Path, pipeline: str = "full") -> int | None:
    """Processed frame count from a scripts/benchmark.py summary JSON."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return int(data["runs"][pipeline]["frames"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def summarize(phases: list[dict]) -> list[dict]:
    """Add delta over idle and J/frame to each phase dict.

    Each phase needs name, duration_s, mean_w and frames (None for idle).
    j_per_frame = mean W x duration / frames (whole laptop);
    j_per_frame_over_idle = (mean W - idle W) x duration / frames.
    """
    idle = next((p["mean_w"] for p in phases if p["name"] == "idle"), math.nan)
    out = []
    for p in phases:
        q = dict(p)
        q["delta_w"] = p["mean_w"] - idle
        f = p.get("frames")
        if f:
            q["j_per_frame"] = p["mean_w"] * p["duration_s"] / f
            q["j_per_frame_over_idle"] = q["delta_w"] * p["duration_s"] / f
        else:
            q["j_per_frame"] = q["j_per_frame_over_idle"] = None
        out.append(q)
    return out


def markdown(rows: list[dict], note: str = "") -> str:
    def fmt(x, spec):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)

    lines = ["| Phase | Duration s | Frames | Mean W | Δ over idle W | J/frame | J/frame over idle |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['duration_s']:.1f} | {fmt(r.get('frames'), 'd')} | "
                     f"{fmt(r['mean_w'], '.2f')} | {fmt(r['delta_w'], '+.2f')} | "
                     f"{fmt(r['j_per_frame'], '.3f')} | {fmt(r['j_per_frame_over_idle'], '.3f')} |")
    if note:
        lines += ["", note]
    return "\n".join(lines)


def run_phase(name: str, cmd: list[str] | None, idle_s: float, bat: Path | None,
              hz: float) -> tuple[dict, list[tuple[float, float]]]:
    t0 = time.monotonic()
    with Sampler(bat, hz) as s:
        if cmd is None:
            time.sleep(idle_s)
            rc = 0
        else:
            print(f"[{name}] {' '.join(cmd)}", file=sys.stderr)
            rc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL).returncode
    dur = time.monotonic() - t0
    return {"name": name, "duration_s": dur, "mean_w": mean_w(s.samples),
            "n_samples": len(s.samples), "returncode": rc}, s.samples


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", "-i", default="samples/clip_A_1m54.mp4")
    ap.add_argument("--max-frames", type=int, default=1800)
    ap.add_argument("--idle", type=float, default=60.0, help="idle baseline seconds")
    ap.add_argument("--hz", type=float, default=5.0, help="sampling rate")
    ap.add_argument("--phases", default="idle,cpu,hailo", help="comma-separated subset of idle,cpu,hailo")
    ap.add_argument("--out-dir", default="out/power")
    ap.add_argument("--dry-run", action="store_true",
                    help="run even on AC power; readings are marked invalid")
    ap.add_argument("--ps-root", default=str(PS_ROOT), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    ps_root = Path(args.ps_root)
    ac = on_ac(ps_root)
    bat = find_battery(ps_root)
    if ac:
        print("on AC: readings invalid (unplug the charger for a real measurement)", file=sys.stderr)
        if not args.dry_run:
            return 2
    if bat is None:
        print("warning: no battery found under " + str(ps_root) + "; power will be NaN", file=sys.stderr)

    out_dir = (ROOT / args.out_dir) if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phases, all_samples = [], {}
    for name in [p.strip() for p in args.phases.split(",") if p.strip()]:
        if name == "idle":
            row, samples = run_phase("idle", None, args.idle, bat, args.hz)
            row["frames"] = None
        elif name in ("cpu", "hailo"):
            tag = f"power_{name}"
            cmd = [sys.executable, "scripts/benchmark.py", "--backend", name, "--input", args.input,
                   "--pipelines", "full", "--max-frames", str(args.max_frames), "--no-show",
                   "--out-dir", str(out_dir), "--tag", tag]
            row, samples = run_phase(name, cmd, 0, bat, args.hz)
            row["frames"] = frames_from_summary(out_dir / f"{tag}_summary.json")
            if row["returncode"] != 0:
                print(f"warning: {name} benchmark exited with {row['returncode']}", file=sys.stderr)
        else:
            ap.error(f"unknown phase: {name}")
        phases.append(row)
        all_samples[name] = samples

    rows = summarize(phases)
    valid = not ac and bat is not None
    note = "" if valid else "**on AC: readings invalid** (dry run only)"
    result = {"valid": valid, "on_ac": ac, "battery": str(bat) if bat else None,
              "input": args.input, "max_frames": args.max_frames, "phases": rows,
              "samples": {k: [[round(t - v[0][0], 3), w] for t, w in v] if v else []
                          for k, v in all_samples.items()}}
    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    print(markdown(rows, note))
    print(f"summary → {json_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
