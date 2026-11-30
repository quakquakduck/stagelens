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
   This is a fair proxy for "the spotlight sends more light than the sensor can hold". It does
   **not** model a real camera tone curve, per-channel hue shifts at clipping, compression,
   motion blur, glare or lens flare.
3. **Restoration.** The production `FaceRestorer` (`src/lighting/restore.py`) with the default
   `lighting` config, except `strength_ema = 1.0` and `track_id = -1` (single frame, no fade-in).
   The face mask comes from the keypoints of the *original* frame.
4. **Metrics** inside the face mask (mask > 0.5), compared with the original frame:
   - **ΔL MAE** — mean |L − L_original| on the LAB L channel (0–100). *Main metric.*
   - **L-PSNR** — PSNR of L vs the original (peak 100).
   - **Detail ratio** — std of high-pass L (L − Gaussian blur, σ = face width / 20) relative to
     the original. 1.0 = same amount of fine texture as the original.
   - **Detail in clipped pixels** — the same ratio, only over face pixels that the degradation
     pushed to max channel ≥ 250 (faces with ≥ 20 such pixels). This is where information is
     actually lost.
   - **Colour drift** — mean |Δa|, |Δb| restored vs degraded (the restorer should only touch L).
   - **Highlight ratio** (L > 0.92) and **hard-clip ratio** (max channel ≥ 250). The highlight
     ratio after restoration is tautological (see above) and is listed only for completeness.
   - **Pixels changed outside the mask** over the whole frame.
   - **Applied strength** (0–1).
   - **Re-detection** at g = 3: does the pose backend still find a face within 0.5 × face width
     of the original centre?

## Results (SYNTHETIC, 30 faces, means; medians in brackets)

| gain g | faces restored | strength | ΔL MAE degraded → restored | L-PSNR (dB) degraded → restored | detail ratio degraded / restored | detail in clipped px degraded / restored | colour drift \|Δa\| / \|Δb\| | hard-clip degraded → restored | changed px outside mask |
|---|---|---|---|---|---|---|---|---|---|
| 1 (control) | 27 % | 0.11 [0.00] | 0.00 → 0.36 | ∞ → 83.0 | 1.00 / 0.99 | 1.00 / 0.97 | 0.04 / 0.04 | 14 % → 11 % | 0 |
| 1.5 | 60 % | 0.30 [0.18] | 8.03 → 6.99 [8.45 → 7.26] | 21.8 → 22.9 | 1.07 / 1.03 | 0.99 / 0.93 | 0.07 / 0.07 | 28 % → 15 % | 0 |
| 2 | 70 % | 0.48 [0.52] | 13.76 → 11.87 [14.37 → 12.23] | 17.1 → 18.3 | 1.08 / 1.03 | 0.96 / 0.88 | 0.09 / 0.08 | 37 % → 16 % | 0 |
| 3 | 83 % | 0.68 [1.00] | 21.63 → 18.29 [22.25 → 19.23] | 13.1 → 14.5 | 1.07 / 0.99 | 0.90 / 0.79 | 0.11 / 0.10 | 51 % → 17 % | 0 |
| 4 | 83 % | 0.76 [1.00] | 26.86 → 22.58 [27.68 → 23.90] | 11.2 → 12.7 | 1.04 / 0.96 | 0.88 / 0.78 | 0.10 / 0.10 | 59 % → 15 % | 0 |

Re-detection at g = 3: original 30/30, degraded 29/30, restored 29/30.

![SYNTHETIC over-exposure: original, degraded g=3, restored, |restored − degraded| × 4](../assets/figures/lighting_synthetic.png)

## What this shows — and what it does not

- **Brightness error goes down, but only partly.** At every gain > 1 the restorer lowers ΔL MAE
  by about 13–16 % (e.g. g = 3: 21.6 → 18.3) and raises L-PSNR by 1.1–1.5 dB. At g = 3 it
  lowered the error on 30/30 faces (no face got worse). It does **not** bring the face back
  to the original: most of the error remains, because the soft-knee only compresses L above
  0.70 with slope 0.5 and cannot undo a 3× gain.
- **It reduces glare more than it restores detail.** Overall fine-texture ratio stays close to
  the original (0.96–1.03). But inside the pixels the degradation actually clipped, the
  restored image has *less* texture than the degraded one (g = 3: 0.90 → 0.79). Clipped areas
  carry no information; compressing their luminance makes them a flatter, less bright grey. So
  the honest claim is "less blown-out", not "detail recovered".
- **Colour is preserved.** Mean |Δa|, |Δb| ≤ 0.11 LAB units (well under 1, roughly invisible).
- **Nothing outside the face mask changes** (0 pixels at every gain).
- **The g = 1 control is not a no-op on real footage.** 8 of 30 *unmodified* real faces already
  had 3–21 % of face pixels above the highlight threshold, so the restorer switched on
  (strength 0.06–1.0) and moved them 0.36 L units on average away from the original. That is
  the intended behaviour (it cannot know the original was "correct"), but it means the
  restorer does alter already-bright stage faces.
- **Detection is unaffected** at g = 3 (29/30 either way); the restorer neither helps nor hurts
  re-detection.
- **Not shown:** real over-lit stage footage, real camera clipping (hue shifts), compression,
  motion, temporal flicker with the EMA on, viewer preference.

## Reproduce

```bash
python scripts/eval_lighting.py --frames 30 --gains 1,1.5,2,3,4 \
    --figure assets/figures/lighting_synthetic.png
```

CPU only, about 2.5 minutes on the dev laptop (about 1 minute with cached detections in
`out/lighting_eval/detections.npz`). Full per-face numbers go to `out/lighting_eval/summary.json`.
Tests for the degradation helper: `tests/test_eval_lighting.py`.
