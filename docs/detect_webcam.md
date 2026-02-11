# Webcam Detection — `detect_webcam.py`

## Purpose
Detects the pixel coordinates `(x, y, w, h)` of a webcam overlay in a screen recording. The webcam is assumed to be anchored to one of the four frame corners.

## Public API
```python
detect_webcam_region(video_path: str) -> tuple[int, int, int, int]
```
Returns `(x, y, w, h)` in source frame pixels. Raises `RuntimeError` if no webcam found.

## Pipeline Overview

```
Sample frames → Variance mask → Dilated blob (corner ID)
                                      ↓
                              Raw mask density (robust edges)
                                      ↓
                              Sobel refinement (precise edges)
                                      ↓
                              2px inset → Face verification
```

## Stage 1: Frame Sampling
- Reads the first `WEBCAM_SAMPLE_DURATION` (5s) of video at `WEBCAM_SAMPLE_EVERY_N` (every 3rd) frame
- Converts to grayscale `float32` and stacks into an `(N, H, W)` array
- Also grabs a single BGR frame (first sampled) for face detection and a frame at ~5s for Sobel analysis

## Stage 2: Variance Map
- Computes per-pixel temporal standard deviation across the stack: `np.std(stack, axis=0)`
- The webcam region has higher variance (face movement, blinking, gestures) while static screen content has near-zero variance
- Thresholds at `WEBCAM_VARIANCE_THRESHOLD` (10.0) to produce a binary mask
- This is the **raw mask** — preserved for density analysis in Stage 4

## Stage 3: Dilated Blob (Corner Identification)
- The raw mask has scattered motion pixels. To form a single connected blob:
  1. Dilate with a 51px elliptical kernel, 2 iterations — connects fragments
  2. Morphological close (31px rect) — fills remaining gaps
  3. Morphological open (21px rect) — removes small noise blobs
- Extract contours, filter by area fraction (0.3%–25% of frame), sort by area descending
- The blob's center determines the corner: `cx > frame_w/2` → right side, `cy > frame_h/2` → bottom

**Why not use this blob directly?** Dilation expands unevenly — the blob is too large in some directions and may miss the actual boundary. It's only used for corner identification and rough bounding.

## Stage 4: Motion Density Edges
- Uses the **raw mask** (before dilation) for precise edge estimation
- Computes motion density per row (sum of active pixels in the blob's x-range, smoothed with a 10px window)
- Finds the last row where density ≥ 5 pixels → `d_bottom` (for top corners)
- Similarly computes motion density per column within the active row range → `d_left`, `d_right`
- This gives a **conservative** estimate — motion doesn't reach the webcam edges because the face is centered, so density edges are typically 50-100px inside the actual boundary

**Why not use `min()`/`max()` of pixel coordinates?** Outlier noise pixels far from the webcam (cursor blinks, UI animations) pull min/max to wrong positions. Density profiles are robust to outliers.

## Stage 5: Sobel Edge Refinement
- For each inner edge, searches for a Sobel gradient peak in the window between the blob edge (outer) and density edge (inner)
- Samples the middle 60% of the perpendicular webcam dimension to avoid corner noise
- **If the Sobel peak ≥ 15.0**: uses the precise Sobel position (visible boundary exists)
- **If the Sobel peak < 15.0**: falls back to the density estimate (no visible boundary, e.g. dark webcam on dark IDE)

**Why two strategies?** Some webcam overlays have a clear visible border (high contrast). Others blend seamlessly into the screen content (dark background on dark IDE). The Sobel threshold automatically selects the right strategy.

## Stage 6: Inner Edge Inset
- After refinement, all inner edges are inset by 2px toward the webcam interior
- This eliminates: (a) thin border artifacts at the webcam boundary, (b) 1-2px of screen content that Sobel includes at the gradient peak

## Stage 7: Face Verification
- Crops the refined region from the BGR frame
- Runs MediaPipe `FaceDetector` (Tasks API, `blaze_face_short_range.tflite` model)
- If a face is detected with confidence ≥ `WEBCAM_FACE_MIN_CONFIDENCE` (0.5), the region is accepted
- Candidates are tried largest-first; first face match wins
- Fallback: if no candidate has a face, returns the largest refined motion region with a warning

## Corner Snapping
The webcam overlay always has two edges touching the frame border. After determining the corner:
- **Corner-touching edges** are snapped to the frame border (e.g., top-right → right edge = `frame_w`, top edge = 0)
- **Inner edges** (the 2 edges not touching the border) are refined through Stages 4-6

| Corner | Snapped edges | Refined edges |
|--------|--------------|---------------|
| Top-right | right, top | left, bottom |
| Top-left | left, top | right, bottom |
| Bottom-right | right, bottom | left, top |
| Bottom-left | left, bottom | right, top |

## Config Constants (`config.py`)

| Constant | Default | Purpose |
|----------|---------|---------|
| `WEBCAM_SAMPLE_DURATION` | 5.0 | Seconds to sample from video start |
| `WEBCAM_SAMPLE_EVERY_N` | 3 | Process every Nth frame |
| `WEBCAM_VARIANCE_THRESHOLD` | 10.0 | Per-pixel std threshold for motion |
| `WEBCAM_MIN_AREA_FRACTION` | 0.003 | Min blob = 0.3% of frame area |
| `WEBCAM_MAX_AREA_FRACTION` | 0.25 | Max blob = 25% of frame area |
| `WEBCAM_DILATE_KERNEL_SIZE` | 51 | Elliptical dilation kernel |
| `WEBCAM_DILATE_ITERATIONS` | 2 | Dilation passes |
| `WEBCAM_CLOSE_KERNEL_SIZE` | 31 | Morphological close kernel |
| `WEBCAM_OPEN_KERNEL_SIZE` | 21 | Morphological open kernel |
| `WEBCAM_FACE_MODEL` | `blaze_face_short_range.tflite` | MediaPipe model file |
| `WEBCAM_FACE_MIN_CONFIDENCE` | 0.5 | Face detection threshold |

## Module-Level Constants (`detect_webcam.py`)

| Constant | Default | Purpose |
|----------|---------|---------|
| `_MIN_SOBEL_PEAK` | 15.0 | Min Sobel gradient to trust refinement |
| `_DENSITY_THRESHOLD` | 5 | Min motion pixels/row to count as active |
| `_DENSITY_SMOOTH_WINDOW` | 10 | Smoothing window for density profiles |
| `_INNER_EDGE_INSET` | 2 | Pixels to inset inner edges inward |

## Debugging Tips
- To see the raw detection: `python -c "from detect_webcam import detect_webcam_region; print(detect_webcam_region('path/to/video.mp4'))"`
- If the webcam is missed: lower `WEBCAM_VARIANCE_THRESHOLD` or increase `WEBCAM_SAMPLE_DURATION`
- If the region is too large: the density threshold or Sobel refinement may be off — check if the video has unusual motion patterns (scrolling, animations) near the webcam
- If face verification fails: check `WEBCAM_FACE_MIN_CONFIDENCE`, ensure the model file exists in project root
- The `--webcam-x/y/w/h` CLI overrides bypass detection entirely for manual testing
