# Sample footage

This folder holds the input clips used for the results in `docs/benchmarks.md`. The video files are **not committed** (see `.gitignore`): they are large, and they are cut from a recording of a performance at an event our own team organised and filmed, so performers' consent and the rights to the performance music are confirmed with the performers before any public redistribution of the footage.

To run StageLens, put any fixed-camera stage video here (or pass any path to `--input`):

```bash
python src/main.py --input samples/your_clip.mp4 --view split --debug
```

Good test footage: fixed camera at the back of the hall, 1 to 6 performers, full bodies in frame, 1080p or better. Very wide groups (more than ~80% of the stage width) fall back to a full frame, and by default a single lead among side performers is not picked (an experimental option, `--set framing.lead_enabled=true`, frames a duo among still side performers but not a near-still soloist; see `docs/benchmarks.md`).

Clips used for the published numbers (not included): clip A (5 dancers, warm / white spotlights), clip B (8 dancers, then solo + 2 kneeling), clip C (6 dancers, blue light), clip D (7 dancers, purple backlight); each is 30 s, 1080p, 60 fps.
