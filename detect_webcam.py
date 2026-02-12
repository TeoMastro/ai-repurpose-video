"""Webcam region detection using temporal motion variance + edge refinement + face verification."""

import os

import cv2
import mediapipe as mp
import numpy as np

import config

# Minimum Sobel gradient to trust edge refinement (below this, use density estimate)
_MIN_SOBEL_PEAK = 15.0
# Minimum motion pixels per row/column to consider as "active" webcam area
_DENSITY_THRESHOLD = 5
# Smoothing window for density profiles
_DENSITY_SMOOTH_WINDOW = 10
# Inset (px) applied to inner edges to avoid including screen content at the boundary
_INNER_EDGE_INSET = 2


def detect_webcam_region(video_path: str) -> tuple[int, int, int, int]:
    """Detect the webcam overlay region in a video.

    Algorithm:
      1. Sample frames, compute per-pixel temporal std deviation
      2. Heavy dilation on thresholded mask to form blob -> identify corner
      3. Motion density profiles on raw mask -> robust edge estimates
      4. Sobel gradient in search window (blob edge to density edge) -> precise
         boundaries when a visible edge exists, density fallback otherwise
      5. MediaPipe face verification on the refined region

    Returns:
        (x, y, w, h) in pixels of the detected webcam region.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_area = frame_w * frame_h

    # --- 1. Sample frames ---
    num_frames = int(fps * config.WEBCAM_SAMPLE_DURATION)
    gray_frames = []
    bgr_frame = None
    frame_idx = 0

    while frame_idx < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % config.WEBCAM_SAMPLE_EVERY_N == 0:
            gray_frames.append(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            )
            if bgr_frame is None:
                bgr_frame = frame.copy()
        frame_idx += 1

    # Grab a frame at ~5s for Sobel edge analysis
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * 5))
    ret, edge_frame = cap.read()
    cap.release()
    if not ret:
        edge_frame = bgr_frame

    if len(gray_frames) < 2:
        raise RuntimeError("Not enough frames to compute motion variance.")

    edge_gray = cv2.cvtColor(edge_frame, cv2.COLOR_BGR2GRAY).astype(np.float64)

    # --- 2. Variance map ---
    stack = np.stack(gray_frames, axis=0)
    std_map = np.std(stack, axis=0)

    raw_mask = (std_map > config.WEBCAM_VARIANCE_THRESHOLD).astype(np.uint8) * 255

    # Dilated mask for blob detection and corner identification
    dilated = raw_mask.copy()
    k_dilate = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (config.WEBCAM_DILATE_KERNEL_SIZE, config.WEBCAM_DILATE_KERNEL_SIZE),
    )
    dilated = cv2.dilate(dilated, k_dilate, iterations=config.WEBCAM_DILATE_ITERATIONS)
    k_close = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (config.WEBCAM_CLOSE_KERNEL_SIZE, config.WEBCAM_CLOSE_KERNEL_SIZE),
    )
    dilated = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, k_close)
    k_open = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (config.WEBCAM_OPEN_KERNEL_SIZE, config.WEBCAM_OPEN_KERNEL_SIZE),
    )
    dilated = cv2.morphologyEx(dilated, cv2.MORPH_OPEN, k_open)

    # --- 3. Extract candidates from dilated mask ---
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        frac = area / total_area
        if config.WEBCAM_MIN_AREA_FRACTION <= frac <= config.WEBCAM_MAX_AREA_FRACTION:
            candidates.append((bx, by, bw, bh, area))

    # Score by corner proximity: prefer candidates anchored to a frame edge
    scored = []
    for cand in candidates:
        bx, by, bw, bh, area = cand
        cs = _corner_score(bx, by, bw, bh, frame_w, frame_h,
                           config.WEBCAM_CORNER_TOLERANCE)
        scored.append((cand, cs))

    anchored = [(c, s) for c, s in scored if s >= config.WEBCAM_CORNER_MIN_SCORE]
    floating = [(c, s) for c, s in scored if s < config.WEBCAM_CORNER_MIN_SCORE]
    # Within each group, sort by area descending
    anchored.sort(key=lambda t: t[0][4], reverse=True)
    floating.sort(key=lambda t: t[0][4], reverse=True)
    candidates = [c for c, _ in anchored + floating]

    if not candidates:
        raise RuntimeError(
            "No motion regions found matching webcam size constraints. "
            "Ensure the video has a visible webcam overlay."
        )

    # --- 4. Refine each candidate and verify face ---
    sobel_x = np.abs(cv2.Sobel(edge_gray, cv2.CV_64F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(edge_gray, cv2.CV_64F, 0, 1, ksize=3))

    model_path = os.path.join(os.path.dirname(__file__), config.WEBCAM_FACE_MODEL)
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        min_detection_confidence=config.WEBCAM_FACE_MIN_CONFIDENCE,
    )

    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
        for bx, by, bw, bh, _ in candidates:
            refined = _refine_to_corner(
                bx, by, bw, bh, frame_w, frame_h,
                raw_mask, sobel_x, sobel_y,
            )
            rx, ry, rw, rh = refined

            crop = bgr_frame[ry : ry + rh, rx : rx + rw]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
            result = detector.detect(mp_image)
            if result.detections:
                print(
                    f"[INFO] Detected webcam region (face verified): "
                    f"x={rx}, y={ry}, w={rw}, h={rh}"
                )
                return refined

    # --- 5. Fallback ---
    bx, by, bw, bh, _ = candidates[0]
    refined = _refine_to_corner(
        bx, by, bw, bh, frame_w, frame_h, raw_mask, sobel_x, sobel_y
    )
    rx, ry, rw, rh = refined
    print(
        f"[WARN] No face detected; using largest motion region: "
        f"x={rx}, y={ry}, w={rw}, h={rh}"
    )
    return refined


def _corner_score(
    bx: int, by: int, bw: int, bh: int,
    frame_w: int, frame_h: int, tolerance: int,
) -> float:
    """Score how well a bounding box is anchored to a frame corner (0.0–1.0)."""
    dist_left = bx
    dist_right = frame_w - (bx + bw)
    dist_top = by
    dist_bottom = frame_h - (by + bh)
    x_score = max(0.0, 1.0 - min(dist_left, dist_right) / tolerance)
    y_score = max(0.0, 1.0 - min(dist_top, dist_bottom) / tolerance)
    return x_score * y_score


def _refine_to_corner(
    bx: int, by: int, bw: int, bh: int,
    frame_w: int, frame_h: int,
    raw_mask: np.ndarray,
    sobel_x: np.ndarray,
    sobel_y: np.ndarray,
) -> tuple[int, int, int, int]:
    """Snap a motion blob to its nearest frame corner, then refine inner edges.

    Uses motion density profiles for robust edge estimates, then attempts Sobel
    refinement. If the Sobel peak is strong (visible boundary exists), it's used;
    otherwise the density estimate is kept.
    """
    cx, cy = bx + bw // 2, by + bh // 2
    on_right = cx > frame_w // 2
    on_bottom = cy > frame_h // 2

    # --- Motion density extents ---
    d_left, d_right, d_top, d_bottom = _density_extent(
        raw_mask, bx, by, bw, bh, frame_w, frame_h
    )

    p = _INNER_EDGE_INSET  # inset to avoid boundary artifacts

    if on_right and not on_bottom:
        # TOP-RIGHT: snap right to frame_w, top to 0; refine left and bottom
        left_x = _refine_edge_x(
            sobel_x, d_left, bx, d_bottom, search_outward=True,
        ) + p
        bottom_y = _refine_edge_y(
            sobel_y, d_bottom, by + bh, left_x, frame_w, search_outward=True,
        ) - p
        return (left_x, 0, frame_w - left_x, bottom_y)

    elif not on_right and not on_bottom:
        # TOP-LEFT: snap left to 0, top to 0; refine right and bottom
        right_x = _refine_edge_x(
            sobel_x, d_right, bx + bw, d_bottom, search_outward=True,
        ) - p
        bottom_y = _refine_edge_y(
            sobel_y, d_bottom, by + bh, 0, right_x, search_outward=True,
        ) - p
        return (0, 0, right_x, bottom_y)

    elif on_right and on_bottom:
        # BOTTOM-RIGHT: snap right to frame_w, bottom to frame_h; refine left and top
        left_x = _refine_edge_x(
            sobel_x, d_left, bx, frame_h - d_top, search_outward=True,
        ) + p
        top_y = _refine_edge_y(
            sobel_y, d_top, by, left_x, frame_w, search_outward=False,
        ) + p
        return (left_x, top_y, frame_w - left_x, frame_h - top_y)

    else:
        # BOTTOM-LEFT: snap left to 0, bottom to frame_h; refine right and top
        right_x = _refine_edge_x(
            sobel_x, d_right, bx + bw, frame_h - d_top, search_outward=True,
        ) - p
        top_y = _refine_edge_y(
            sobel_y, d_top, by, 0, right_x, search_outward=False,
        ) + p
        return (0, top_y, right_x, frame_h - top_y)


def _density_extent(
    raw_mask: np.ndarray,
    bx: int, by: int, bw: int, bh: int,
    frame_w: int, frame_h: int,
) -> tuple[int, int, int, int]:
    """Find the motion density extent of the webcam region.

    Uses per-row and per-column sums of raw motion pixels (before dilation)
    within and around the blob area. Returns (left, right, top, bottom).
    """
    w = _DENSITY_SMOOTH_WINDOW

    # Expand search area slightly beyond blob
    x_lo = max(0, bx - bw // 4)
    x_hi = min(frame_w, bx + bw + bw // 4)

    # Motion per row in the blob's x-range
    mpr = raw_mask[:, x_lo:x_hi].sum(axis=1) / 255.0
    mpr_smooth = np.convolve(mpr, np.ones(w) / w, mode="same")
    active_rows = np.where(mpr_smooth >= _DENSITY_THRESHOLD)[0]

    if len(active_rows) == 0:
        return (bx, bx + bw, by, by + bh)

    d_top = int(active_rows[0])
    d_bottom = int(active_rows[-1])

    # Motion per column in the active row range
    mpc = raw_mask[d_top:d_bottom, :].sum(axis=0) / 255.0
    mpc_smooth = np.convolve(mpc, np.ones(w) / w, mode="same")
    active_cols = np.where(mpc_smooth >= _DENSITY_THRESHOLD)[0]

    if len(active_cols) == 0:
        return (bx, bx + bw, d_top, d_bottom)

    d_left = int(active_cols[0])
    d_right = int(active_cols[-1])

    return (d_left, d_right, d_top, d_bottom)


def _refine_edge_x(
    sobel_x: np.ndarray,
    density_x: int,
    blob_x: int,
    webcam_h: int,
    search_outward: bool,
) -> int:
    """Refine a vertical edge using Sobel, searching from density to blob extent.

    If the Sobel peak is strong, uses it. Otherwise falls back to density estimate.
    """
    frame_h, frame_w = sobel_x.shape
    margin = 30

    # Search window: from blob edge (outer) to density edge (inner)
    if blob_x < density_x:
        x_lo = max(0, blob_x - margin)
        x_hi = min(frame_w, density_x + margin)
    else:
        x_lo = max(0, density_x - margin)
        x_hi = min(frame_w, blob_x + margin)

    # Sample the middle 60% of the webcam height
    y_lo = int(webcam_h * 0.2)
    y_hi = int(webcam_h * 0.8)
    y_lo = max(0, y_lo)
    y_hi = min(frame_h, y_hi)

    if x_hi <= x_lo or y_hi <= y_lo:
        return density_x

    profile = sobel_x[y_lo:y_hi, x_lo:x_hi].mean(axis=0)
    if profile.max() >= _MIN_SOBEL_PEAK:
        return int(x_lo + np.argmax(profile))
    return density_x


def _refine_edge_y(
    sobel_y: np.ndarray,
    density_y: int,
    blob_y: int,
    webcam_x_lo: int,
    webcam_x_hi: int,
    search_outward: bool,
) -> int:
    """Refine a horizontal edge using Sobel, searching from density to blob extent.

    If the Sobel peak is strong, uses it. Otherwise falls back to density estimate.
    """
    frame_h, frame_w = sobel_y.shape
    margin = 30

    # Search window: from blob edge to density edge
    if blob_y < density_y:
        y_lo = max(0, blob_y - margin)
        y_hi = min(frame_h, density_y + margin)
    else:
        y_lo = max(0, density_y - margin)
        y_hi = min(frame_h, blob_y + margin)

    # Sample the middle 60% of the webcam width
    span = webcam_x_hi - webcam_x_lo
    x_lo = webcam_x_lo + int(span * 0.2)
    x_hi = webcam_x_hi - int(span * 0.2)

    if y_hi <= y_lo or x_hi <= x_lo:
        return density_y

    profile = sobel_y[y_lo:y_hi, x_lo:x_hi].mean(axis=1)
    if profile.max() >= _MIN_SOBEL_PEAK:
        return int(y_lo + np.argmax(profile))
    return density_y
