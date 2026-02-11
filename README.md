# AI Video Repurposer

Convert long-form screen recordings (with webcam overlay) into short-form vertical clips (1080x1920) — similar to Opus Clip / Vizard.ai.

## How It Works

1. **Webcam Detection** — Automatically detects the webcam overlay region using boundary edge scoring (anchors candidates to frame corners, measures gradient contrast along inner edges)
2. **Transcription** — Extracts audio and transcribes with OpenAI Whisper API
3. **Moment Detection** — Uses GPT-4o to find the most engaging moment matching your prompt
4. **Composition** — Creates a vertical clip with webcam on top, centered screen content on bottom

## Requirements

- Python 3.10+
- OpenAI API key

## Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate
# Activate (macOS/Linux)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set your API key
set OPENAI_API_KEY=sk-...          # Windows
export OPENAI_API_KEY=sk-...       # macOS/Linux
```

## Usage

```bash
# Basic — finds the most engaging moment automatically
python main.py path/to/recording.mp4

# With a specific prompt
python main.py path/to/recording.mp4 --prompt "find the part where I explain RAG pipelines"

# Custom output directory
python main.py path/to/recording.mp4 --output-dir my_clips

# Override webcam region (pixels)
python main.py path/to/recording.mp4 --webcam-x 1420 --webcam-y 20 --webcam-w 460 --webcam-h 340

# Custom clip duration constraints
python main.py path/to/recording.mp4 --min-duration 20 --max-duration 45
```

## Output

Clips are saved to the `output/` directory as 1080x1920 H.264/AAC MP4 files, ready for YouTube Shorts, TikTok, or Instagram Reels.

## Project Structure

```
ai-repurpose-video/
├── main.py             # CLI entry point
├── pipeline.py         # Pipeline orchestration
├── detect_webcam.py    # Webcam detection (boundary edge scoring)
├── transcribe.py       # Audio extraction + Whisper
├── moments.py          # GPT moment detection
├── compose.py          # Video composition
├── config.py           # Configuration constants
├── requirements.txt    # Python dependencies
└── output/             # Generated clips
```
