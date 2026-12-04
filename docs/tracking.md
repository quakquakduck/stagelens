# Following one performer (offline)

Follow mode is part of the director-assisted tool (`scripts/director_cut.py`). It is offline: detections are saved once on the UGen300 and replayed on the CPU, so it is not real-time and the performance numbers in [benchmarks.md](benchmarks.md) do not apply to it. The measured results are in [benchmarks.md, "Follow one performer"](benchmarks.md#director-assisted-mode-offline-not-real-time); this page only describes how it works and where it stops working.

## Choosing the performer

In `segments.yaml`, a segment names a performer instead of a preset:

```yaml
segments:
  - {start: 14, end: 30, follow: {id: 28}}                        # track id
  - {start: 20, end: 30, follow: {at: 21.0, x: 820, y: 540}}      # the person whose box contains this source-frame point at t = 21 s
```

Track ids are shown in the `raw (ids)` column of `preview` and listed in `tracks.md` (first and last second, mean position). There is no click interface; the point is typed into the file.

## What happens when the id changes

The tracker sometimes gives the same dancer a new id (occlusion, crossing). When the followed id disappears, the follower hands over to a new id if all of these hold:

- its centre is within 0.6 × the target's height, and its height is within 40% (the reference height is the largest box of the last second, because the keypoint box shrinks while someone is hidden);
- it has not been on screen together with the target for 0.5 s or more (those are other people);
- by default, its torso clothing colour matches (`follow_color: true`; `false` = position and height only).

With no handover for 2 s, the segment falls back to the default preset. Every pick, handover and give-up is written to `render_report.json` (`follow_events`), so a wrong handover can be fixed by adding a segment that re-picks the performer at that time.

## Evidence and limits

- Tried on two clips (B and C in benchmarks.md); handovers were checked by eye on saved frames. The clothing-colour cue and the 9:16 output are covered by unit tests (`tests/test_director.py`, `tests/test_vertical.py`) but have no measured results yet.
- A single-colour wash or silhouettes make re-identification by clothing unreliable.
- When performers are small in the frame (about 180 px tall in 1080p on clip C), the crop is centred on the performer but still contains the neighbours.
- Following is offline only.
