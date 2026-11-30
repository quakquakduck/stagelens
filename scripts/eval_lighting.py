"""SYNTHETIC over-exposure evaluation of the face lighting restoration (src/lighting).

Real stage footage has no "correctly lit" ground truth, so this script makes one:
take real frames from samples/*.mp4, detect people with the CPU pose backend, and
over-expose each face artificially with a Gaussian spotlight applied in *linear*
light and clipped at 1.0 (the sensor limit). The untouched frame is the ground
truth; we then run the production FaceRestorer on the degraded frame and measure
how close the result gets back to the original inside the face mask.

What this can show: whether the restorer moves the face luminance back toward a
properly exposed version, whether it keeps fine detail, keeps colour, and leaves
everything outside the face mask alone.
What it cannot show: a real camera's RAW / tone-curve clipping (per-channel clipping in
linear sRGB here does shift hue, but not the way a real sensor pipeline does), video
compression, motion blur, glare / lens flare, or viewer preference. It is NOT
evidence on real over-lit stage footage.

Usage (CPU only, ~a few minutes):
    python scripts/eval_lighting.py --frames 30 --gains 1,1.5,2,3,4
Outputs: out/lighting_eval/summary.json and (with --figure) a comparison figure.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.datatypes import Person  # noqa: E402
from src.lighting.masks import face_mask, face_region  # noqa: E402
from src.lighting.restore import FaceRestorer, to_lab  # noqa: E402

LABEL = "SYNTHETIC over-exposure"


# ---------------------------------------------------------------- degradation
def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055)


def spotlight_gain(shape: tuple[int, ...], cx: float, cy: float, sigma: float, gain: float,
                   cutoff: float = 4.0) -> np.ndarray:
    """Gaussian gain map 1 + (gain-1)·exp(-r²/2σ²); exactly 1 beyond `cutoff`·σ."""
    H, W = shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma * sigma)
    g = 1.0 + (gain - 1.0) * np.exp(-0.5 * r2)
    g[r2 > cutoff * cutoff] = 1.0
    return g.astype(np.float32)


def overexpose(img: np.ndarray, cx: float, cy: float, sigma: float, gain: float) -> np.ndarray:
    """Multiply scene light by a spotlight in linear RGB, clip at the sensor limit, back to sRGB uint8.

    Only pixels where the gain map > 1 are recomputed, so gain=1 and pixels beyond 4σ are bit-exact.
    """
    out = img.copy()
    if gain <= 1.0:
        return out
    G = spotlight_gain(img.shape, cx, cy, sigma, gain)
    sel = G > 1.0
    lin = srgb_to_linear(img[sel].astype(np.float32) / 255.0)
    lin = np.clip(lin * G[sel][:, None], 0.0, 1.0)
    out[sel] = np.clip(linear_to_srgb(lin) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- metrics
def l_psnr(mse: float) -> float:
    """PSNR on LAB L (peak 100). Identical images give +inf (not a sentinel that would skew means)."""
    return float("inf") if mse == 0 else float(10 * np.log10(100.0 ** 2 / mse))


def _ratio_corr(a: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """(std ratio, Pearson correlation) of a high-pass signal vs the original's."""
    ratio = float(a.std() / max(ref.std(), 1e-6))
    corr = float(np.corrcoef(a, ref)[0, 1]) if a.std() > 0 and ref.std() > 0 else float("nan")
    return ratio, corr


def face_metrics(orig: np.ndarray, deg: np.ndarray, rest: np.ndarray, person: Person, lcfg) -> dict | None:
    """Metrics inside the face core (mask > 0.5); None when the person has no usable face."""
    face = face_region(person, lcfg.feather, lcfg.min_face_px)
    if face is None:
        return None
    got = face_mask(face, orig.shape)
    if got is None:
        return None
    mask, (x0, y0, x1, y1) = got
    sel = mask > 0.5
    if not sel.any():
        return None
    labs = {k: to_lab(im[y0:y1, x0:x1]) for k, im in (("orig", orig), ("deg", deg), ("rest", rest))}
    Ls = {k: v[..., 0] for k, v in labs.items()}                     # 0–100
    hp_sigma = max(0.5, face.width / 20.0)
    hp2d = {k: L - cv2.GaussianBlur(L, (0, 0), hp_sigma) for k, L in Ls.items()}
    hp = {k: v[sel] for k, v in hp2d.items()}

    m = {}
    for k in ("orig", "deg", "rest"):
        roi = {"orig": orig, "deg": deg, "rest": rest}[k][y0:y1, x0:x1]
        m[f"highlight_{k}"] = float((Ls[k][sel] > lcfg.highlight_thr * 100).mean())
        m[f"hardclip_{k}"] = float((roi.max(axis=2)[sel] >= 250).mean())
    for k in ("deg", "rest"):
        d = Ls[k][sel] - Ls["orig"][sel]
        m[f"dL_mae_{k}"] = float(np.abs(d).mean())
        m[f"L_mse_{k}"] = float(np.mean(d ** 2))
        m[f"L_psnr_{k}"] = l_psnr(m[f"L_mse_{k}"])
        m[f"detail_{k}"], m[f"detail_corr_{k}"] = _ratio_corr(hp[k], hp["orig"])
    # Detail where the degradation saturated the pixel. Two masks, both in the degraded image:
    #  - clip1: any channel ≥ 250 (on skin usually R only; G/B, and so most of L, still carry texture)
    #  - clip3: all channels ≥ 250, eroded by 2·hp_sigma so the high-pass blur cannot pull in
    #    texture from unclipped neighbours. Only clip3 is "information actually gone".
    roi_deg = deg[y0:y1, x0:x1]
    clip1 = (roi_deg.max(axis=2) >= 250) & sel
    r = int(np.ceil(2 * hp_sigma))
    clip3 = cv2.erode(((roi_deg.min(axis=2) >= 250) & sel).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    for name, cm in (("clip1", clip1), ("clip3", clip3)):
        m[f"{name}_px"] = int(cm.sum())
        for k in ("deg", "rest"):
            m[f"detail_{name}_{k}"] = (_ratio_corr(hp2d[k][cm], hp2d["orig"][cm])[0]
                                       if cm.sum() >= 20 else float("nan"))
    m["drift_a"] = float(np.abs(labs["rest"][..., 1][sel] - labs["deg"][..., 1][sel]).mean())
    m["drift_b"] = float(np.abs(labs["rest"][..., 2][sel] - labs["deg"][..., 2][sel]).mean())
    # pixels changed outside the feathered mask support (mask == 0), over the whole frame.
    # The feather halo 0 < mask ≤ 0.5 is blended by design and is in neither metric region.
    full = np.zeros(orig.shape[:2], np.float32)
    full[y0:y1, x0:x1] = mask
    changed = np.any(rest != deg, axis=2)
    m["changed_outside_mask"] = int((changed & (full <= 0)).sum())
    m["changed_total"] = int(changed.sum())
    m["face_width"] = float(face.width)
    return m


# ---------------------------------------------------------------- data
def sample_faces(videos: list[Path], n_frames: int, min_face: float, cache: Path, lcfg,
                 per_video: int = 12) -> list[dict]:
    """Pick up to n_frames frames (one largest face each, width ≥ min_face) spread over the videos."""
    params = dict(videos=[v.name for v in videos], min_face=float(min_face), per_video=int(per_video),
                  min_face_px=float(lcfg.min_face_px), feather=float(lcfg.feather))
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        cached = json.loads(str(z["params"])) if "params" in z else None
        items = list(z["items"])
        if cached is None:
            print(f"warning: {cache} has no stored parameters; assuming it matches {params}", file=sys.stderr)
        if (cached is None or cached == params) and len(items) >= n_frames:
            keep = np.linspace(0, len(items) - 1, n_frames).round().astype(int)
            return [items[i] for i in keep]
    from src.config import load_config
    from src.detection import make_backend

    cfg = load_config(["--backend", "cpu"])
    backend = make_backend(cfg)
    items = []
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue
        for idx in np.unique(np.linspace(total * 0.05, total * 0.95, per_video).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            best = None
            for p in backend.infer(frame):
                f = face_region(p, lcfg.feather, lcfg.min_face_px)
                if f is not None and f.width >= min_face and (best is None or f.width > best[1].width):
                    best = (p, f)
            if best is not None:
                p = best[0]
                items.append(dict(video=v.name, frame=int(idx), keypoints=p.keypoints, scores=p.scores,
                                  bbox=p.bbox))
        cap.release()
    # spread the selection evenly over all qualifying frames
    if len(items) > n_frames:
        keep = np.linspace(0, len(items) - 1, n_frames).round().astype(int)
        items = [items[i] for i in keep]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, items=np.array(items, dtype=object), params=json.dumps(params))
    return items


def read_frame(path: Path, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read {path}:{idx}")
    return frame


def to_person(it: dict) -> Person:
    return Person(np.asarray(it["keypoints"], np.float32), np.asarray(it["scores"], np.float32),
                  np.asarray(it["bbox"], np.float32), track_id=-1)


def found_again(persons: list[Person], face, lcfg) -> bool:
    for p in persons:
        f = face_region(p, lcfg.feather, lcfg.min_face_px)
        if f is not None and np.hypot(f.cx - face.cx, f.cy - face.cy) < 0.5 * face.width:
            return True
    return False


# ---------------------------------------------------------------- figure
def _panel(img: np.ndarray, face, size: int, text: str) -> np.ndarray:
    half = int(max(face.width * 0.8, 24))
    cx, cy = int(face.cx), int(face.cy)
    H, W = img.shape[:2]
    x0, y0 = max(0, cx - half), max(0, cy - half)
    x1, y1 = min(W, cx + half), min(H, cy + half)
    crop = cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_CUBIC)
    bar = np.full((44, size, 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(bar, LABEL, (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1, cv2.LINE_AA)
    return cv2.vconcat([bar, crop])


def make_figure(rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, object, dict]], gain: float,
                path: Path, size: int = 300) -> None:
    out_rows = []
    for orig, deg, rest, face, m in rows:
        diff = np.clip(np.abs(rest.astype(np.int16) - deg.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        out_rows.append(cv2.hconcat([
            _panel(orig, face, size, "original (ground truth)"),
            _panel(deg, face, size, f"degraded g={gain:g}  dL={m['dL_mae_deg']:.1f}"),
            _panel(rest, face, size, f"restored  dL={m['dL_mae_rest']:.1f}"),
            _panel(diff, face, size, "|restored - degraded| x4"),
        ]))
    fig = cv2.vconcat(out_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), fig)


# ---------------------------------------------------------------- main
def summarize(rows: list[dict]) -> dict:
    """Per-metric mean / median / n over finite values. NaN (e.g. detail_clip* with < 20 clipped px)
    and inf (L_psnr of an untouched face) are left out of mean/median; inf is counted in n_inf.
    L_psnr_pooled_* is the PSNR of the mean MSE over all faces (well defined even with untouched faces)."""
    if not rows:
        return {}
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        n_inf = int(np.isinf(v).sum())
        v = v[np.isfinite(v)]
        out[k] = {"mean": float(v.mean()) if v.size else None,
                  "median": float(np.median(v)) if v.size else None, "n": int(v.size)}
        if n_inf:
            out[k]["n_inf"] = n_inf
    for k in ("deg", "rest"):
        if f"L_mse_{k}" in rows[0]:
            mse = float(np.mean([r[f"L_mse_{k}"] for r in rows]))
            out[f"L_psnr_pooled_{k}"] = {"mean": l_psnr(mse), "median": None, "n": len(rows)}
    if "dL_mae_rest" in rows[0]:
        d = np.array([r["dL_mae_rest"] - r["dL_mae_deg"] for r in rows])
        out["faces_dL"] = {"better": int((d < -1e-9).sum()), "unchanged": int((np.abs(d) <= 1e-9).sum()),
                           "worse": int((d > 1e-9).sum())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--gains", default="1,1.5,2,3,4")
    ap.add_argument("--min-face", type=float, default=24.0, help="minimum face width in pixels")
    ap.add_argument("--sigma-mult", type=float, default=1.5, help="spotlight sigma = mult × face width")
    ap.add_argument("--redetect-gain", type=float, default=3.0, help="0 to skip re-detection")
    ap.add_argument("--cache", default="out/lighting_eval/detections.npz")
    ap.add_argument("--out", default="out/lighting_eval/summary.json")
    ap.add_argument("--figure", help="write comparison figure (e.g. assets/figures/lighting_synthetic.png)")
    ap.add_argument("--figure-gain", type=float, default=3.0)
    args = ap.parse_args()

    from src.config import Config
    lcfg = replace(Config().lighting, strength_ema=1.0)     # stateless: one frame, no fade-in
    gains = [float(g) for g in args.gains.split(",")]
    t0 = time.time()
    videos = sorted((ROOT / "samples").glob("*.mp4"))
    items = sample_faces(videos, args.frames, args.min_face, ROOT / args.cache, lcfg)
    print(f"{len(items)} faces sampled ({time.time() - t0:.0f}s)", file=sys.stderr)

    per_gain: dict[str, list[dict]] = {str(g): [] for g in gains}
    redetect = {"deg": 0, "rest": 0, "orig": 0, "n": 0}
    fig_rows = []
    backend = None
    for i, it in enumerate(items):
        orig = read_frame(ROOT / "samples" / it["video"], it["frame"])
        person = to_person(it)
        face = face_region(person, lcfg.feather, lcfg.min_face_px)
        if face is None:
            print(f"  skip {it['video']}:{it['frame']}: no usable face", file=sys.stderr)
            continue
        for g in gains:
            deg = overexpose(orig, face.cx, face.cy, args.sigma_mult * face.width, g)
            rest = deg.copy()
            stats = FaceRestorer(lcfg, collect_stats=True).apply(rest, [person])
            m = face_metrics(orig, deg, rest, person, lcfg)
            if m is None:
                continue
            m["strength"] = float(stats[0].strength) if stats else 0.0
            m["over_after_stat"] = float(stats[0].over_after) if stats and stats[0].over_after is not None else 0.0
            m["restored"] = int(m["strength"] > 1e-3)
            m["id"] = f"{it['video']}:{it['frame']}"
            per_gain[str(g)].append(m)
            if args.figure and g == args.figure_gain:
                fig_rows.append((orig, deg, rest, face, m))
            if args.redetect_gain and g == args.redetect_gain:
                if backend is None:
                    from src.config import load_config
                    from src.detection import make_backend
                    cfg = load_config(["--backend", "cpu"])
                    backend = make_backend(cfg)
                redetect["orig"] += found_again(backend.infer(orig), face, lcfg)
                redetect["deg"] += found_again(backend.infer(deg), face, lcfg)
                redetect["rest"] += found_again(backend.infer(rest), face, lcfg)
                redetect["n"] += 1
        print(f"  [{i + 1}/{len(items)}] {it['video']}:{it['frame']} face {face.width:.0f}px", file=sys.stderr)

    summary = {
        "label": LABEL,
        "n_faces": len(items),
        "gains": gains,
        "sigma_mult": args.sigma_mult,
        "lighting_cfg": vars(lcfg),
        "per_gain": {g: summarize(rows) for g, rows in per_gain.items()},
        # same, over faces the restorer actually changed (strength > 1e-3): colour drift etc.
        # are trivially 0 on untouched faces, so the all-face mean would dilute them
        "per_gain_restored": {g: summarize([r for r in rows if r["restored"]]) for g, rows in per_gain.items()},
        "per_face": per_gain,
        "redetect": {"gain": args.redetect_gain, **redetect},
        "seconds": time.time() - t0,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=float))

    if args.figure and fig_rows:
        # two largest faces make the clearest figure
        fig_rows.sort(key=lambda r: -r[3].width)
        make_figure(fig_rows[:2], args.figure_gain, ROOT / args.figure)

    print(f"{LABEL} — {len(items)} faces, {summary['seconds']:.0f}s")
    print("gain  restored better/same/worse  dL_MAE deg->rest [median]   pooled L-PSNR  "
          "detail ratio|corr deg/rest   drift a/b (restored faces)  hl deg->rest  clip deg->rest  outside")
    for g, s in summary["per_gain"].items():
        mm = {k: v["mean"] for k, v in s.items() if isinstance(v, dict) and "mean" in v}
        md = {k: v["median"] for k, v in s.items() if isinstance(v, dict) and "median" in v}
        sr = summary["per_gain_restored"][g]
        fd = s["faces_dL"]
        drift = (f"{sr['drift_a']['mean']:.2f}/{sr['drift_b']['mean']:.2f}" if sr else "  -  ")
        print(f"{float(g):4.1f}  {mm['restored']:6.0%}   {fd['better']:2d}/{fd['unchanged']:2d}/{fd['worse']:2d}   "
              f"{mm['dL_mae_deg']:5.2f} -> {mm['dL_mae_rest']:5.2f} [{md['dL_mae_deg']:5.2f} -> {md['dL_mae_rest']:5.2f}]  "
              f"{mm['L_psnr_pooled_deg']:5.1f} -> {mm['L_psnr_pooled_rest']:4.1f}  "
              f"{mm['detail_deg']:.2f}|{mm['detail_corr_deg']:.2f} / {mm['detail_rest']:.2f}|{mm['detail_corr_rest']:.2f}  "
              f"{drift}  {mm['highlight_deg']:.0%}->{mm['highlight_rest']:.0%}  "
              f"{mm['hardclip_deg']:.0%}->{mm['hardclip_rest']:.0%}  {mm['changed_outside_mask']:.0f}")
        for name, desc in (("clip1", "any channel >= 250"), ("clip3", "all channels >= 250, eroded")):
            if mm.get(f"detail_{name}_deg") is not None:
                print(f"      detail in {desc} px (n={s[f'detail_{name}_deg']['n']} faces): "
                      f"deg {mm[f'detail_{name}_deg']:.2f}, rest {mm[f'detail_{name}_rest']:.2f}")
    if redetect["n"]:
        print(f"re-detection at g={args.redetect_gain:g}: orig {redetect['orig']}/{redetect['n']}, "
              f"degraded {redetect['deg']}/{redetect['n']}, restored {redetect['rest']}/{redetect['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
