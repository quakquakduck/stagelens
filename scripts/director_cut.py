"""導播輔助模式（director-assisted，離線）：逐段挑選 wide / normal / sensitive 三種運鏡版本。

全自動即時模式（UGen300）的數字不適用於這裡：這是事後製作用的附加功能，在 CPU 上重播存下的偵測。

    # 1. 只有這一步需要 NPU：跑一次偵測並存檔
    python scripts/director_cut.py detect --input samples/clip_B_4m06.mp4 --backend hailo --max-frames 1800
    # 2. 三個版本並排預覽 + 每秒時間軸 + segments.yaml 範本（CPU，不重跑偵測）
    python scripts/director_cut.py preview --input samples/clip_B_4m06.mp4 --max-frames 1800
    # 3. 照 segments.yaml 輸出正式影片（換段時虛擬攝影機平滑推拉）
    python scripts/director_cut.py render --input samples/clip_B_4m06.mp4 --max-frames 1800 \\
        --segments out/director/clip_B_4m06/segments.yaml -o out/director/clip_B_4m06/director.mp4

segments.yaml 只寫要改的段落，其他時間用 default：
    default: normal
    transition_s: 0.5
    segments:
      - {start: 13.5, end: 17.0, preset: sensitive}
      - {start: 20.0, end: 30.0, follow: {id: 3}}                    # 只追焦 3 號（編號看 preview 的 raw 欄 / tracks.md）
      - {start: 30.0, end: 40.0, follow: {at: 31.0, x: 820, y: 540}}  # 31 s 時框住原畫面 (820, 540) 的人
追焦對象消失時會接手附近新出現的人；接錯了就在那個秒數補一段 follow 重新指定（看 render_report.json 的 follow_events）。
看完成品覺得哪段不好，只要改這個檔再跑一次 render（不用重跑 detect）。
直式（9:16，每位舞者一支短影片）：render 加 --output-size 1080x1920；--review 另存左原片 / 右輸出的對照影片。
所有 main.py 的參數（--config、--set、--detect-every ...）都可以使用。
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.capture import VideoSource  # noqa: E402
from src.config import _read_yaml, build_parser, config_from_args  # noqa: E402
from src.detection import make_backend  # noqa: E402
from src.detection.replay import RecordingBackend, ReplayBackend, load_detections, save_detections  # noqa: E402
from src.framing.director import DirectorPlan, MultiPresetPlanner, load_segments  # noqa: E402
from src.output import make_writer  # noqa: E402
from src.overlay.draw import CROP_COLOR, draw_label, draw_persons, draw_rect, fit_into  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402
from src.utils.metrics import QualityMetrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRESET_DIR = ROOT / "configs" / "presets"
PRESETS = ("wide", "normal", "sensitive")
WATERMARK = "director-assisted (offline)"


def preset_framing(base_framing, name: str):
    """base 的 framing 設定（含使用者的 --config / --set）再套上 configs/presets/<name>.yaml 的 framing 段。"""
    data = _read_yaml(PRESET_DIR / f"{name}.yaml")
    extra = set(data) - {"framing"}
    if extra:
        raise SystemExit(f"preset {name}: only 'framing' may be overridden, got {sorted(extra)}")
    fc = copy.deepcopy(base_framing)
    for k, v in (data.get("framing") or {}).items():
        if not hasattr(fc, k):
            raise SystemExit(f"preset {name}: unknown key framing.{k}")
        setattr(fc, k, v)
    return fc


def preset_cfgs(cfg) -> dict:
    return {n: preset_framing(cfg.framing, n) for n in PRESETS}


def work_dir(args, cfg) -> Path:
    return Path(args.out_dir) if args.out_dir else ROOT / "out" / "director" / Path(cfg.input).stem


def frame_limit(src: VideoSource, cfg) -> int | None:
    return min(src.frame_count or 0, cfg.max_frames or 10**9) or None


# ---------------------------------------------------------------- detect
def cmd_detect(args, cfg) -> int:
    out = work_dir(args, cfg)
    src = VideoSource(cfg.input)
    backend = RecordingBackend(make_backend(cfg))
    total = frame_limit(src, cfg)
    n = 0
    try:
        for idx, frame in tqdm(src, total=total, desc="detect", unit="frame"):
            if cfg.max_frames and idx >= cfg.max_frames:
                break
            if idx % cfg.detect_every == 0:      # 跟 Pipeline 同樣的節奏：重播時一次 infer 對一筆
                backend.infer(frame)
            n += 1
    finally:
        src.release()
        backend.close()
    meta = {"input": str(Path(cfg.input).resolve()), "frames": n, "fps": src.fps,
            "width": src.width, "height": src.height, "detect_every": cfg.detect_every,
            "backend": backend.name}
    path = out / "detections.npz"
    save_detections(path, backend.records, meta)
    print(f"{len(backend.records)} detection calls over {n} frames → {path}")
    return 0


def load_for(args, cfg, src: VideoSource):
    path = work_dir(args, cfg) / "detections.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found — run `director_cut.py detect` first")
    records, meta = load_detections(path)
    if meta["detect_every"] != cfg.detect_every:
        raise SystemExit(f"detections were made with detect_every={meta['detect_every']}, "
                         f"now {cfg.detect_every}; pass --detect-every {meta['detect_every']}")
    if Path(meta["input"]).name != Path(cfg.input).name or (meta["width"], meta["height"]) != (src.width, src.height):
        raise SystemExit(f"detections belong to {meta['input']} ({meta['width']}x{meta['height']})")
    if cfg.max_frames is None or cfg.max_frames > meta["frames"]:
        cfg.max_frames = meta["frames"]          # 只能重播偵測過的範圍
    return records, meta


# ---------------------------------------------------------------- preview
def cmd_preview(args, cfg) -> int:
    out = work_dir(args, cfg)
    src = VideoSource(cfg.input)
    records, meta = load_for(args, cfg, src)
    pcfgs = preset_cfgs(cfg)
    columns = list(PRESETS)
    plan = load_segments(args.segments, PRESETS) if args.segments else None
    if plan is not None:
        columns.append("director")

    cell = (args.cell_width, round(args.cell_width * src.height / src.width / 2) * 2)
    scale = cell[0] / src.width
    # 預覽格子跟原畫面同比例（為了標 id 好對照）；直式輸出時預覽仍用原比例，避免畫面被拉伸
    for fc in pcfgs.values():
        fc.aspect = cell[0] / cell[1]
    tracks: dict[int, dict] = {}
    pipes, metrics = {}, {}
    for name in columns:
        c = copy.deepcopy(cfg)
        c.lighting.enabled = False                # 預覽只看運鏡，燈光不影響挑段
        c.view, c.output_size, c.debug = "output", cell, False
        planner = None
        if name == "director":
            planner = MultiPresetPlanner(src.width, src.height, src.fps, pcfgs, plan)
        else:
            c.framing = pcfgs[name]
        c.framing = copy.deepcopy(c.framing)
        c.framing.aspect = cell[0] / cell[1]
        pipes[name] = Pipeline(c, src.width, src.height, src.fps, backend=ReplayBackend(records), planner=planner)
        metrics[name] = QualityMetrics(src.width, src.height, c.framing)

    video = out / "preview.mp4"
    writer = make_writer(str(video), (cell[0] * (len(columns) + 1), cell[1]), src.fps, None, cfg.encoder)
    total = frame_limit(src, cfg)
    try:
        for idx, frame in tqdm(src, total=total, desc="preview", unit="frame"):
            if cfg.max_frames and idx >= cfg.max_frames:
                break
            t = idx / src.fps
            tiles = [None]
            for name in columns:
                view, res = pipes[name].process(idx, frame, t)
                metrics[name].update(res)
                label = name
                if name == "director":
                    label += f": {pipes[name].planner.active_preset}"
                label += f"  {pipes[name].camera.zoom:.2f}x" + ("  lead" if res.lead_ids else "")
                draw_label(view, label, (8, 22), font_scale=0.5)
                tiles.append(view)
            persons = pipes[columns[0]].persons              # 每欄的 tracker 都一樣（同一份偵測）
            if idx % cfg.detect_every == 0:
                update_tracks(tracks, persons, t)
            tiles[0] = raw_with_ids(frame, persons, cell, scale)
            strip = np.hstack(tiles)
            draw_label(strip, f"{t:6.1f} s", (8, cell[1] - 10), font_scale=0.6)
            writer.write(strip)
    finally:
        src.release()
        writer.close()

    timeline = {name: {"per_second": m.per_second(), "quality": m.summary()} for name, m in metrics.items()}
    (out / "timeline.json").write_text(json.dumps(timeline, indent=2), encoding="utf-8")
    md = timeline_markdown(timeline, columns)
    (out / "timeline.md").write_text(md, encoding="utf-8")
    (out / "tracks.md").write_text(tracks_markdown(tracks, src.width, src.height), encoding="utf-8")
    tmpl = out / "segments.yaml"
    if tmpl.exists() and not args.overwrite_template:
        print(f"keeping existing {tmpl} (use --overwrite-template to regenerate)")
    else:
        tmpl.write_text(segments_template(timeline), encoding="utf-8")
    print(md)
    print(f"preview → {video}\ntimeline → {out / 'timeline.md'}\ntracks → {out / 'tracks.md'}\n"
          f"segments template → {tmpl}")
    return 0


def raw_with_ids(frame, persons, cell, scale):
    """原畫面縮小 + 每個人頭上標 track id（追焦段落用這個編號，或用原畫面座標點人）。"""
    tile = cv2.resize(frame, cell, interpolation=cv2.INTER_AREA)
    for p in persons:
        if p.track_id < 0:
            continue
        x, y = (p.bbox[0] + p.bbox[2]) / 2 * scale, p.bbox[1] * scale
        cv2.rectangle(tile, (int(p.bbox[0] * scale), int(p.bbox[1] * scale)),
                      (int(p.bbox[2] * scale), int(p.bbox[3] * scale)), (0, 200, 255), 1)
        draw_label(tile, str(p.track_id), (int(x) - 6, max(int(y) - 4, 12)), font_scale=0.45)
    draw_label(tile, "raw (ids)", (8, 22), font_scale=0.5)
    return tile


def update_tracks(tracks: dict, persons, t: float) -> None:
    for p in persons:
        if p.track_id < 0:
            continue
        cx, cy = (p.bbox[0] + p.bbox[2]) / 2, (p.bbox[1] + p.bbox[3]) / 2
        r = tracks.setdefault(p.track_id, {"first": t, "last": t, "n": 0, "x": 0.0, "y": 0.0})
        r["last"], r["n"], r["x"], r["y"] = t, r["n"] + 1, r["x"] + cx, r["y"] + cy


def tracks_markdown(tracks: dict, W: int, H: int) -> str:
    lines = [f"# track ids（原畫面 {W}x{H}；同一個人換號時，看哪個新 id 在附近出現）", "",
             "| id | first s | last s | detections | mean center (x, y) |", "|---|---|---|---|---|"]
    for tid, r in sorted(tracks.items(), key=lambda kv: kv[1]["first"]):
        lines.append(f"| {tid} | {r['first']:.1f} | {r['last']:.1f} | {r['n']} | "
                     f"({r['x'] / r['n']:.0f}, {r['y'] / r['n']:.0f}) |")
    return "\n".join(lines) + "\n"


def timeline_markdown(timeline: dict, columns: list[str]) -> str:
    per = {n: {r["s"]: r for r in timeline[n]["per_second"]} for n in columns}
    secs = sorted(set().union(*[set(p) for p in per.values()]))
    lines = ["| s | " + " | ".join(columns) + " |", "|---|" + "---|" * len(columns)]
    for s in secs:
        cells = []
        for n in columns:
            r = per[n].get(s)
            cells.append("" if r is None else f"{r['zoom']:.2f}x" + (" L" if r["lead"] >= 0.5 else ""))
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("L = lead active in ≥50% of the second's frames")
    return "\n".join(lines) + "\n"


def segments_template(timeline: dict, min_gap: float = 0.3) -> str:
    """把 sensitive 比 normal 放大多 ≥min_gap 倍的連續秒數列成「建議」（註解掉，由人決定要不要用）。"""
    norm = {r["s"]: r["zoom"] for r in timeline["normal"]["per_second"]}
    sens = {r["s"]: r["zoom"] for r in timeline["sensitive"]["per_second"]}
    runs, cur = [], None
    for s in sorted(sens):
        hit = s in norm and sens[s] - norm[s] >= min_gap
        if hit and cur is None:
            cur = [s, s + 1]
        elif hit:
            cur[1] = s + 1
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    out = ["# director-assisted 段落設定：只寫要改的段落，其他時間用 default。",
           "# preset: wide | normal | sensitive；時間單位秒，[start, end)。",
           "# 只追焦一個人：{start: 20.0, end: 30.0, follow: {id: 3}}（編號看 preview 的 raw 欄 / tracks.md），",
           "#   或 {start: 20.0, end: 30.0, follow: {at: 21.0, x: 820, y: 540}}（at 秒時框住原畫面 (x, y) 的人）。",
           "default: normal", "transition_s: 0.5", "segments: []"]
    if runs:
        out.append("# 建議（sensitive 比 normal 放大多 ≥%.1fx 的秒數；看過 preview.mp4 再決定）。" % min_gap)
        out.append("# 要用的話，把上面的 segments: [] 換成下面幾行並取消註解：")
        out.append("# segments:")
        out += [f"#   - {{start: {a}.0, end: {b}.0, preset: sensitive}}" for a, b in runs]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- render
def cmd_render(args, cfg) -> int:
    if not args.segments:
        raise SystemExit("render needs --segments segments.yaml")
    out = work_dir(args, cfg)
    src = VideoSource(cfg.input)
    records, meta = load_for(args, cfg, src)
    plan: DirectorPlan = load_segments(args.segments, PRESETS)
    planner = MultiPresetPlanner(src.width, src.height, src.fps, preset_cfgs(cfg), plan)
    pipe = Pipeline(cfg, src.width, src.height, src.fps, backend=ReplayBackend(records, name="replay"),
                    planner=planner, collect_stats=True)
    metrics = QualityMetrics(src.width, src.height, cfg.framing)
    video = cfg.output or str(out / "director.mp4")
    Path(video).parent.mkdir(parents=True, exist_ok=True)
    writer = make_writer(video, cfg.output_size, src.fps, src.path, cfg.encoder)
    review, rsize = None, REVIEW_SIZE
    if args.review:
        rpath_v = str(Path(video).with_name(Path(video).stem + "_review.mp4"))
        rsize = review_size(src.width, src.height, *cfg.output_size)
        review = make_writer(rpath_v, rsize, src.fps, None, cfg.encoder)
    total = frame_limit(src, cfg)
    prev, max_pan, max_dzoom = None, 0.0, 0.0
    crop_ws = []
    switches = []
    last_preset = None
    try:
        for idx, frame in tqdm(src, total=total, desc="render", unit="frame"):
            if cfg.max_frames and idx >= cfg.max_frames:
                break
            t = idx / src.fps
            view, res = pipe.process(idx, frame, t)
            metrics.update(res)
            st = pipe.camera.state.copy()
            if prev is not None:                  # 每幀平移 / 縮放量（相對畫面寬），檢查換段時有沒有跳鏡
                max_pan = max(max_pan, float(np.hypot(*(st[:2] - prev[:2])) / src.width))
                max_dzoom = max(max_dzoom, float(abs(st[2] - prev[2]) / src.width))
            prev = st
            crop_ws.append(float(st[2]))
            if planner.active_preset != last_preset:
                switches.append({"t": round(t, 3), "preset": planner.active_preset})
                last_preset = planner.active_preset
            # 固定標示，不能關：讓觀眾知道這段不是全自動即時輸出
            # 字級以短邊為準：直式 1080x1920 跟橫式 1920x1080 一樣大
            fs = max(0.5, min(view.shape[:2]) / 1080 * 0.7)
            draw_label(view, WATERMARK, (view.shape[1] - int(330 * fs / 0.7), view.shape[0] - int(16 * fs)),
                       font_scale=fs)
            if args.show_preset:
                src_label = planner.active_preset
                if src_label.startswith("follow:") and planner.lead_ids:
                    src_label = f"follow id {planner.lead_ids[0]}"
                draw_label(view, f"{src_label}  blend {planner.blend:.2f}",
                           (int(12 * fs), view.shape[0] - int(56 * fs)), font_scale=fs)
            writer.write(view)
            if review is not None:
                review.write(review_frame(frame, view, res, planner.lead_ids, t, rsize))
    finally:
        src.release()
        writer.close()
        if review is not None:
            review.close()
        pipe.close()

    fc = cfg.framing
    report = {"input": cfg.input, "segments": str(args.segments), "video": video, "switches": switches,
              "follow_events": planner.follow_events(),
              "max_pan_per_frame_w": max_pan, "max_zoom_step_per_frame_w": max_dzoom,
              "camera_caps_w": {"max_pan_xy": float(np.hypot(fc.max_pan, fc.max_pan)), "max_zoom": fc.max_zoom},
              # 畫質代價：輸出 1 像素對應幾個原畫面像素的倒數（> 1 = 放大，越大越糊）
              "output_size": list(cfg.output_size),
              "crop_w_px": {q: float(np.percentile(crop_ws, p)) for q, p in (("p10", 10), ("p50", 50), ("p90", 90))}
              if crop_ws else None,
              "upscale": {q: float(cfg.output_size[0] / np.percentile(crop_ws, p)) for q, p in (("p50", 50), ("max", 0))}
              if crop_ws else None,
              "quality": metrics.summary(), "per_second": metrics.per_second()}
    rpath = out / "render_report.json"
    rpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"video → {video}\nreport → {rpath}")
    print(f"switches: {switches}")
    for e in planner.follow_events():
        print(f"follow: {e}")
    print(f"max pan/frame {max_pan:.4f} W (cap {report['camera_caps_w']['max_pan_xy']:.4f}), "
          f"max zoom step {max_dzoom:.4f} W (cap {fc.max_zoom:.4f})")
    return 0


REVIEW_SIZE = (1920, 1080)


def review_size(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """review 畫布大小：直式原片用原尺寸（左原片、右輸出各一個全高直條，不縮小），其他維持 1920x1080。"""
    if src_h <= src_w:
        return REVIEW_SIZE
    rw = max(2, round(src_h * out_w / out_h / 2) * 2)
    return (src_w + rw, src_h)


def review_frame(frame, out, res, follow_ids, t: float, size=REVIEW_SIZE) -> np.ndarray:
    """對照畫面（預設 1920x1080）：左 = 原畫面 + 所有人物框 + 裁切框（綠）+ 追焦對象（黃粗框），右 = 輸出。

    直式輸出時右邊是全高的直條，左邊放原畫面；橫式輸出時左右各半。
    直式原片的畫布由 review_size() 決定（例如 2160x1920），兩邊都不縮小。
    """
    W, H = size
    oh, ow = out.shape[:2]
    rw = min(W // 2 if size == REVIEW_SIZE else W, max(2, round(H * ow / oh / 2) * 2))
    lw = W - rw
    left, s, off = fit_into(frame, lw, H)
    draw_persons(left, res.persons, s, off)
    if res.crop is not None:
        draw_rect(left, res.crop, CROP_COLOR, 3, scale=s, offset=off)
    for p in res.persons:
        if p.track_id in (follow_ids or ()):
            draw_rect(left, p.bbox, (0, 255, 255), 5, scale=s, offset=off)
            draw_label(left, f"follow {p.track_id}", (p.bbox[0] * s + off[0], max(20, p.bbox[1] * s + off[1] - 8)),
                       (0, 255, 255), 0.7)
    draw_label(left, f"{t:6.1f} s", (12, H - 16), font_scale=0.8)
    right, _, _ = fit_into(out, rw, H)
    return np.hstack([left, right])


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = {"detect": cmd_detect, "preview": cmd_preview, "render": cmd_render}
    if not argv or argv[0] not in cmds:
        print(__doc__)
        return 2
    cmd = argv.pop(0)
    ap = build_parser(f"StageLens director-assisted cut: {cmd}")
    ap.add_argument("--out-dir", help="working dir (default: out/director/<input stem>)")
    ap.add_argument("--segments", help="segments.yaml (render; optional 4th column in preview)")
    ap.add_argument("--cell-width", type=int, default=480, help="preview: width of each column")
    ap.add_argument("--overwrite-template", action="store_true", help="preview: regenerate segments.yaml")
    ap.add_argument("--show-preset", action="store_true", help="render: also print the active preset")
    ap.add_argument("--review", action="store_true",
                    help="render: also write <output>_review.mp4 (raw + boxes left, output right; 1920x1080, or full-size side by side for portrait sources, e.g. 2160x1920)")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    cfg.show = False
    if cfg.input is None or cfg.input.isdigit():
        ap.error("--input must be a video file")
    return cmds[cmd](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
