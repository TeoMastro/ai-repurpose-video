"""Video composition — creates vertical clips with webcam on top, screen on bottom."""

import os

from moviepy import VideoFileClip, CompositeVideoClip

import config
import cv2
import numpy as np


def compose_clip(
    video_path: str,
    moment: dict,
    webcam_region: tuple[int, int, int, int],
    output_dir: str = config.DEFAULT_OUTPUT_DIR,
) -> str:
    """Compose a vertical clip from a moment in the source video.

    Layout (1080x1920):
        - Top: webcam region scaled to 1080px wide, aspect ratio preserved
        - Bottom: screen content (excluding webcam area) filling remaining space

    Args:
        video_path: Path to the source video.
        moment: Dict with 'title', 'start', 'end' keys.
        webcam_region: (x, y, w, h) pixel coordinates of the webcam overlay.
        output_dir: Directory to write the output clip.

    Returns:
        Path to the output clip file.
    """
    os.makedirs(output_dir, exist_ok=True)

    title = moment["title"]
    start = moment["start"]
    end = moment["end"]

    print(f"[INFO] Composing clip: {title} ({start:.1f}s - {end:.1f}s)")

    # Load the subclip
    source = VideoFileClip(video_path).subclipped(start, end)
    src_w, src_h = source.size

    wx, wy, ww, wh = webcam_region
    print(f"[INFO] Source: {src_w}x{src_h}, webcam at ({wx},{wy}) size {ww}x{wh}")

    # === TOP: Webcam section ===
    # Crop just the webcam overlay, scale to 1080px wide, keep aspect ratio.
    webcam_clip = source.cropped(x1=wx, y1=wy, x2=wx + ww, y2=wy + wh)
    webcam_scale = config.OUTPUT_WIDTH / ww
    webcam_new_h = int(wh * webcam_scale)
    webcam_clip = webcam_clip.resized((config.OUTPUT_WIDTH, webcam_new_h))
    print(f"[INFO] Webcam section: {config.OUTPUT_WIDTH}x{webcam_new_h}")

    # === BOTTOM: Screen content section ===
    screen_section_h = config.OUTPUT_HEIGHT - webcam_new_h
    target_aspect = config.OUTPUT_WIDTH / screen_section_h

    # Crop the screen content EXCLUDING the webcam overlay area.
    # The webcam is in a corner. We crop the largest rectangle from
    # the source frame that avoids the webcam region.
    #
    # Strategy: crop the left portion of the frame (to the left of the webcam)
    # since the webcam is typically in the top-right corner.
    # If the webcam is on the left side, crop the right portion instead.
    webcam_center_x = wx + ww / 2

    if webcam_center_x > src_w / 2:
        # Webcam is on the right side — use left portion
        screen_crop_x = 0
        screen_avail_w = wx  # everything left of the webcam
    else:
        # Webcam is on the left side — use right portion
        screen_crop_x = wx + ww
        screen_avail_w = src_w - screen_crop_x

    # Calculate crop dimensions to match the target aspect ratio
    screen_crop_w = screen_avail_w
    screen_crop_h = int(screen_crop_w / target_aspect)

    if screen_crop_h > src_h:
        # Not enough vertical space, constrain by height
        screen_crop_h = src_h
        screen_crop_w = int(screen_crop_h * target_aspect)

    # Center horizontally within the available screen area
    # screen_crop_x += (screen_avail_w - screen_crop_w) // 2

    # --- SMART STATIC CROP ---
    # Find the most "interesting" horizontal slice of the available column.
    # We analyze a frame from the middle of the clip.
    mid_t = (end - start) / 2
    try:
        # Get frame at mid point (relative time)
        # Note: source is already subclipped, so relative time
        frame = source.get_frame(mid_t)
        
        # We need to analyze ONLY the available column
        # Crop frame to (screen_crop_x, 0, screen_crop_x+screen_avail_w, src_h)
        # Note: `screen_crop_x` currently holds the START of the column (0 or wx+ww)
        col_start_x = screen_crop_x 
        col_frame = frame[:, col_start_x:col_start_x + screen_avail_w]
        
        # Find best offset within this column
        # We need a window of width `screen_crop_w`
        best_offset_x = _find_best_crop_offset(col_frame, screen_crop_w)
        
        # Apply offset
        screen_crop_x += best_offset_x
        print(f"[INFO] Smart Crop: Selected offset {best_offset_x} (out of {screen_avail_w})")
        
    except Exception as e:
        print(f"[WARN] Smart Crop failed ({e}), falling back to center.")
        screen_crop_x += (screen_avail_w - screen_crop_w) // 2

    # Center vertically
    screen_crop_y = (src_h - screen_crop_h) // 2

    print(f"[INFO] Screen crop: x={screen_crop_x}, y={screen_crop_y}, "
          f"w={screen_crop_w}, h={screen_crop_h}")

    screen_clip = source.cropped(
        x1=screen_crop_x, y1=screen_crop_y,
        x2=screen_crop_x + screen_crop_w, y2=screen_crop_y + screen_crop_h,
    )
    screen_clip = screen_clip.resized((config.OUTPUT_WIDTH, screen_section_h))
    print(f"[INFO] Screen section: {config.OUTPUT_WIDTH}x{screen_section_h}")

    # === COMPOSE ===
    final = CompositeVideoClip(
        [
            webcam_clip.with_position((0, 0)),
            screen_clip.with_position((0, webcam_new_h)),
        ],
        size=(config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT),
    )
    final = final.with_fps(config.OUTPUT_FPS)

    # Write output
    safe_title = "".join(c if c.isalnum() or c == "_" else "_" for c in title)
    output_path = os.path.join(output_dir, f"{safe_title}.mp4")

    print(f"[INFO] Writing clip to {output_path}...")
    final.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac",
        fps=config.OUTPUT_FPS,
        logger=None,
    )

    source.close()
    final.close()

    print(f"[INFO] Clip saved: {output_path}")
    return output_path


def _find_best_crop_offset(img_rgb: np.ndarray, crop_w: int) -> int:
    """Find the horizontal offset that maximizes edge density."""
    h, w, _ = img_rgb.shape
    
    if crop_w >= w:
        return 0
        
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # Sobel Edge Detection
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y)
    
    # Project density to X-axis (sum vertical columns)
    # result shape: (w,)
    col_sums = np.sum(magnitude, axis=0)
    
    # Sliding window sum using convolution
    # We want to find index 'i' that maximizes sum(col_sums[i : i+crop_w])
    window = np.ones(crop_w)
    # mode='valid' means the output consists only of those elements 
    # where the kernel fully overlaps with the input array.
    max_sums = np.convolve(col_sums, window, mode='valid')
    
    best_offset = np.argmax(max_sums)
    return int(best_offset)
