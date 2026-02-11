"""Orchestrates the full video repurposing pipeline."""

from moviepy import VideoFileClip

import config
from detect_webcam import detect_webcam_region
from transcribe import transcribe
from moments import find_moment
from compose import compose_clip


def run(
    video_path: str,
    prompt: str = config.DEFAULT_MOMENT_PROMPT,
    output_dir: str = config.DEFAULT_OUTPUT_DIR,
    webcam_override: tuple[int, int, int, int] | None = None,
    min_duration: float = config.MIN_CLIP_DURATION,
    max_duration: float = config.MAX_CLIP_DURATION,
) -> list[str]:
    """Run the full pipeline: detect webcam → transcribe → find moment → compose.

    Args:
        video_path: Path to the source video file.
        prompt: What to search for in the video.
        output_dir: Directory for output clips.
        webcam_override: Optional (x, y, w, h) to skip auto-detection.
        min_duration: Minimum clip duration in seconds.
        max_duration: Maximum clip duration in seconds.

    Returns:
        List of output file paths.
    """
    print("=" * 60)
    print("  AI Video Repurposer")
    print("=" * 60)
    print(f"[INFO] Video: {video_path}")
    print(f"[INFO] Prompt: {prompt}")
    print()

    # Step 1: Detect webcam region
    print("[STEP 1/4] Detecting webcam region...")
    if webcam_override:
        webcam_region = webcam_override
        print(f"[INFO] Using manual webcam override: {webcam_region}")
    else:
        webcam_region = detect_webcam_region(video_path)
    print()

    # Step 2: Transcribe
    print("[STEP 2/4] Transcribing audio...")
    transcript = transcribe(video_path, output_dir=output_dir)
    print()

    # Step 3: Find moment
    print("[STEP 3/4] Finding best moment...")
    clip_info = VideoFileClip(video_path)
    video_duration = clip_info.duration
    clip_info.close()

    moment = find_moment(
        transcript, prompt, video_duration,
        min_duration=min_duration, max_duration=max_duration,
    )
    print()

    # Step 4: Compose clip
    print("[STEP 4/4] Composing vertical clip...")
    output_path = compose_clip(video_path, moment, webcam_region, output_dir)
    print()

    print("=" * 60)
    print(f"  Done! Output: {output_path}")
    print("=" * 60)

    return [output_path]
