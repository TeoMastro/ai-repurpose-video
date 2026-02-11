"""CLI entry point for the AI Video Repurposer."""

import argparse
import os
import sys

import config
import pipeline


def main():
    parser = argparse.ArgumentParser(
        description="AI Video Repurposer — convert long-form screen recordings "
                    "into short-form vertical clips.",
    )
    parser.add_argument(
        "video",
        help="Path to the source video file",
    )
    parser.add_argument(
        "--prompt",
        default=config.DEFAULT_MOMENT_PROMPT,
        help="What to search for in the video "
             "(default: find the most engaging moment)",
    )
    parser.add_argument(
        "--output-dir",
        default=config.DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {config.DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=config.MIN_CLIP_DURATION,
        help=f"Minimum clip duration in seconds (default: {config.MIN_CLIP_DURATION})",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=config.MAX_CLIP_DURATION,
        help=f"Maximum clip duration in seconds (default: {config.MAX_CLIP_DURATION})",
    )
    parser.add_argument("--webcam-x", type=int, help="Webcam region X offset (pixels)")
    parser.add_argument("--webcam-y", type=int, help="Webcam region Y offset (pixels)")
    parser.add_argument("--webcam-w", type=int, help="Webcam region width (pixels)")
    parser.add_argument("--webcam-h", type=int, help="Webcam region height (pixels)")

    args = parser.parse_args()

    # Validate video file exists
    if not os.path.isfile(args.video):
        print(f"[ERROR] Video file not found: {args.video}")
        sys.exit(1)

    # Validate API key
    if not config.OPENAI_API_KEY:
        print("[ERROR] OPENAI_API_KEY environment variable is not set.")
        print("  Set it with: set OPENAI_API_KEY=sk-...")
        sys.exit(1)

    # Build webcam override if all four values provided
    webcam_override = None
    webcam_args = [args.webcam_x, args.webcam_y, args.webcam_w, args.webcam_h]
    if all(v is not None for v in webcam_args):
        webcam_override = (args.webcam_x, args.webcam_y,
                           args.webcam_w, args.webcam_h)
    elif any(v is not None for v in webcam_args):
        print("[ERROR] If specifying webcam region, all four values are required: "
              "--webcam-x, --webcam-y, --webcam-w, --webcam-h")
        sys.exit(1)

    # Run pipeline
    pipeline.run(
        video_path=args.video,
        prompt=args.prompt,
        output_dir=args.output_dir,
        webcam_override=webcam_override,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
    )


if __name__ == "__main__":
    main()
