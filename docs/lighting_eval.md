# Lighting restoration — SYNTHETIC over-exposure evaluation

> **Everything on this page is SYNTHETIC.** The over-exposure is added by a script to real
> frames. It is not a measurement on real over-lit stage footage, and it says nothing about
> whether viewers prefer the restored image.

## Why synthetic

Real stage footage has no "correctly lit" version to compare against, so the earlier
"overexposed-pixel ratio before/after" number cannot tell whether the restorer brings the face
*back* to anything. Also, that ratio is close to 0 after restoration **by construction**: the
soft-knee maps L = 1.0 to 0.85, below the 0.92 highlight threshold. So we make our own ground
truth: take a real frame, over-expose the face artificially, restore it, and compare with the
untouched frame.

## Method

1. **Frames.** 30 frames from the six clips in `samples/` (12 evenly spaced candidates per clip,
   then 30 picked evenly from the ones that qualify). People come from the CPU pose backend
   (rtmlib, default `balanced` RTMPose). One face per frame (the largest), face width ≥ 24 px
   (median 48 px, range 33–95 px).
2. **Degradation.** Convert sRGB → linear light, multiply by a Gaussian spotlight centred on the
   keypoint face centre (σ = 1.5 × face width, peak gain g, gain is exactly 1 beyond 4σ), clip at
   1.0 (sensor limit), convert back to sRGB uint8. g ∈ {1 (control), 1.5, 2, 3, 4}.
   This is a fair proxy for "the spotlight sends more light than the sensor can hold". Clipping
   each channel in linear sRGB does shift hue where one channel saturates first, but it does
   **not** model a real camera's RAW / tone-curve clipping, compression, motion blur, glare or
   lens flare.
3. **Restoration.** The production `FaceRestorer` (`src/lighting/restore.py`) with the default
   `lighting` config, except `strength_ema = 1.0` and `track_id = -1` (single frame, no fade-in).
   The face mask comes from the keypoints of the *original* frame.
4. **Metrics** inside the face core (mask > 0.5), compared with the original frame. The
   feathered edge (0 < mask ≤ 0.5) is blended by design and is in neither the face metrics
   nor the "outside" count:
   - **ΔL MAE** — mean |L − L_original| on the LAB L channel (0–100). *Main metric.* We also
     count faces where it got better / stayed the same / got worse.
   - **L-PSNR** — PSNR of L vs the original (peak 100), *pooled*: computed from the mean MSE
     over all 30 faces. (A per-face mean is not usable: an untouched face has PSNR = ∞.)
   - **Detail ratio | corr** — std of high-pass L (L − Gaussian blur, σ = face width / 20)
     relative to the original, and the Pearson correlation of that high-pass with the
     original's. The ratio alone can mislead: the gain itself raises contrast in unclipped
     pixels (L ∝ Y^1/3), which can cancel lost texture elsewhere; the correlation checks that
     it is the *same* texture.
   - **Detail in clipped pixels** — the std ratio over face pixels the degradation saturated,
     with two masks on the degraded frame (only faces with ≥ 20 such pixels; *n* in the table):
     *any channel ≥ 250* (on skin usually only R; G and B, and so most of L, still carry
     texture) and *all channels ≥ 250*, eroded by 2 × the high-pass σ so the blur cannot pull in
     texture from unclipped neighbours. Only the second is "information actually gone".
   - **Colour drift** — mean |Δa|, |Δb| restored vs degraded over the faces the restorer changed
     (the restorer should only touch L; untouched faces would dilute the mean with zeros).
   - **Highlight ratio** (L > 0.92) and **hard-clip ratio** (max channel ≥ 250). The highlight
     ratio after restoration is close to 0 by construction (see above), so it is not in the
     table; it is in `summary.json` and the script's printout.
   - **Pixels changed outside the mask** (mask = 0) over the whole frame.
   - **Applied strength** (0–1); a face counts as "restored" when strength > 0.001.
   - **Re-detection** at g = 3: does the pose backend still find a face within 0.5 × face width
     of the original centre?

## Results (SYNTHETIC, 30 faces, means; medians in brackets)

| gain g | faces restored | ΔL MAE: better / same / worse | strength | ΔL MAE degraded → restored | pooled L-PSNR (dB) degraded → restored | detail ratio \| corr, degraded / restored | detail, any-channel clipped px, degraded / restored (n) | colour drift \|Δa\| / \|Δb\| (restored faces) | hard-clip degraded → restored | changed px outside mask |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (control) | 27 % (8) | 0 / 22 / 8 | 0.11 [0.00] | 0.00 → 0.36 [0.00 → 0.00] | ∞ → 38.4 | 1.00 \| 1.00 / 0.99 \| 1.00 | 1.00 / 0.97 (23) | 0.14 / 0.15 | 14 % → 11 % | 0 |
| 1.5 | 60 % (18) | 18 / 12 / 0 | 0.30 [0.18] | 8.03 → 6.99 [8.45 → 7.26] | 21.5 → 22.7 | 1.07 \| 0.99 / 1.03 \| 0.98 | 0.99 / 0.93 (27) | 0.12 / 0.12 | 28 % → 15 % | 0 |
| 2 | 70 % (21) | 21 / 9 / 0 | 0.48 [0.52] | 13.76 → 11.87 [14.37 → 12.23] | 16.8 → 18.1 | 1.08 \| 0.96 / 1.03 \| 0.94 | 0.96 / 0.88 (27) | 0.13 / 0.12 | 37 % → 16 % | 0 |
| 3 | 83 % (25) | 25 / 5 / 0 | 0.68 [1.00] | 21.63 → 18.29 [22.25 → 19.23] | 12.9 → 14.3 | 1.07 \| 0.89 / 0.99 \| 0.87 | 0.90 / 0.79 (27) | 0.13 / 0.12 | 51 % → 17 % | 0 |
| 4 | 83 % (25) | 25 / 5 / 0 | 0.76 [1.00] | 26.86 → 22.58 [27.68 → 23.90] | 11.1 → 12.4 | 1.04 \| 0.83 / 0.96 \| 0.81 | 0.88 / 0.78 (28) | 0.13 / 0.12 | 59 % → 15 % | 0 |

Detail in **all-channel** clipped pixels (eroded) — only a few faces have ≥ 20 such pixels:
g = 2: 0.03 → 0.06 (n = 2), g = 3: 0.03 → 0.05 (n = 4), g = 4: 0.01 → 0.04 (n = 5); none at
g ≤ 1.5. "Same" in the better/same/worse column means the restorer left the face untouched
(strength 0, below the 2 % highlight trigger).

Re-detection at g = 3: original 30/30, degraded 29/30, restored 29/30.

The comparison figure (original, degraded g = 3, restored, |restored − degraded| × 4 for two faces) is
not included in this repository: it is cropped from downloaded performance footage and shows
identifiable faces, so we do not publish it. Generate it locally with the command under
[Reproduce](#reproduce).

## What this shows — and what it does not

- **Brightness error goes down, but only partly.** At every gain > 1 the restorer lowers the
  mean ΔL MAE by 13–16 % (e.g. g = 3: 21.6 → 18.3) and raises pooled L-PSNR by 1.2–1.4 dB. At
  g = 3 it lowered the error on 25/30 faces, left 5/30 untouched (their highlight ratio stayed
  under the trigger) and made none worse. It does **not** bring the face back to the original:
  most of the error (84–87 %) remains, because the soft-knee only compresses L above 0.70 with
  slope 0.5 and cannot undo a 3× gain.
- **It dims blown-out highlights; it does not recover clipped detail.** Overall texture is
  roughly kept (std ratio 0.96–1.03, correlation with the original barely changes:
  g = 3: 0.89 → 0.87). Where only one channel clipped (mostly R on skin), texture survives in
  the other channels and the restorer *lowers* it somewhat (g = 3: 0.90 → 0.79), because the
  soft-knee compresses the surviving contrast. Where all channels clipped there is essentially
  no texture to begin with (ratio ≤ 0.03), and restoration adds only a little CLAHE structure
  (≤ 0.06) — not the original detail. So the honest claim is "less blown-out", not
  "detail recovered".
- **Colour is preserved.** On the faces it changed, mean |Δa|, |Δb| ≤ 0.15 LAB units (max
  over any face 0.27), well under 1 and roughly invisible.
- **Nothing outside the feathered face mask changes** (0 pixels at every gain).
- **The g = 1 control is not a no-op on real footage.** 8 of 30 *unmodified* real faces already
  had 3–21 % of face pixels above the highlight threshold, so the restorer switched on
  (strength 0.06–1.0) and moved those 8 faces 1.4 L units on average away from the original
  (0.36 over all 30). That is the intended behaviour (it cannot know the original was
  "correct"), but it means the restorer does alter already-bright stage faces.
- **Detection is unaffected** at g = 3 (29/30 either way); the restorer neither helps nor hurts
  re-detection.
- **Not shown:** real over-lit stage footage, real camera RAW / tone-curve clipping,
  compression, motion, temporal flicker with the EMA on, viewer preference.

## Reproduce

```bash
python scripts/eval_lighting.py --frames 30 --gains 1,1.5,2,3,4 \
    --figure out/lighting_eval/figure.png
```

CPU only, about 2.5 minutes on the dev laptop (under 1 minute with cached detections in
`out/lighting_eval/detections.npz`). Full per-face numbers go to `out/lighting_eval/summary.json`.
Tests for the degradation and metric helpers: `tests/test_eval_lighting.py`.
