# AI Video Repurposer

## Project Overview
Python CLI tool that converts long-form screen recordings (with webcam overlay) into short-form vertical clips (1080x1920). Uses OpenAI Whisper for transcription, GPT-4o for moment detection, and MoviePy/OpenCV/MediaPipe for video composition.

## Architecture
- `main.py` — CLI entry point (argparse)
- `pipeline.py` — Orchestrates the full pipeline
- `detect_webcam.py` — Webcam detection via motion variance + Sobel refinement + MediaPipe face verification (see `docs/detect_webcam.md` for deep dive)
- `transcribe.py` — Audio extraction + Whisper API transcription
- `moments.py` — GPT-4o moment detection from transcript
- `compose.py` — Video composition (webcam top, screen bottom)
- `config.py` — All configuration constants

## Key Dependencies
- `openai` — Whisper + GPT APIs
- `moviepy` (v2.x) — Video processing (use `subclipped`, `cropped`, `resized`, `with_position`, NOT the v1.x names)
- `opencv-python` — Frame sampling, morphology, Sobel edge analysis
- `mediapipe` (v0.10.32+) — Face detection via Tasks API (`mp.tasks.vision.FaceDetector`, NOT `mp.solutions`)
- `blaze_face_short_range.tflite` — MediaPipe face model, must be in project root

## Running
```
python main.py path/to/video.mp4 --prompt "find the part about X"
```
Requires `OPENAI_API_KEY` environment variable.

## Webcam Detection
Multi-stage pipeline: temporal motion variance identifies the webcam blob, motion density profiles find robust edges, Sobel gradient refines when a visible boundary exists, and MediaPipe verifies a face is present. Assumes webcam is anchored to a frame corner. Works with dark-on-dark boundaries (no visible edge) by falling back to density-based estimates. A 2px inset on inner edges prevents boundary artifacts. All tuning constants are in `config.py` under `WEBCAM_*`.

## Composition Layout
Webcam on top scaled to 1080px wide, natural aspect ratio preserved (no height cap). Screen content below, cropped from the side opposite the webcam and centered both horizontally and vertically. Layout is computed dynamically from the detected region.

## Output
Clips are written to `output/` as 1080x1920 H.264 MP4 files.
