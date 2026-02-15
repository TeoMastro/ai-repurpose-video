# AI Video Repurposer

AI Video Repurposer is a command-line tool that automatically converts long-form screen recordings (with a webcam overlay) into short-form vertical clips (1080×1920) ready for YouTube Shorts, TikTok, or Instagram Reels. Point it at a recording, describe what you're looking for (e.g., *"the part where I explain RAG pipelines"*), and it will transcribe the audio, find the matching moment using semantic search, and compose a polished vertical clip — webcam on top, screen content on bottom — all in a single command.

## How It Works

1. **Webcam Detection** — Detects the webcam overlay using temporal motion variance (pixels that move = the speaker), morphological filtering to form a blob, Sobel edge refinement for pixel-precise boundaries, and MediaPipe face verification to confirm it's a real webcam
2. **Transcription** — Extracts audio and transcribes with OpenAI Whisper, producing timestamped segments
3. **Moment Detection** — Two-stage pipeline: embeds all transcript segments using `text-embedding-3-small`, retrieves the top-K most relevant via cosine similarity (with neighbor expansion), then asks GPT to select the best continuous time range from those candidates
4. **Composition** — Creates a vertical clip with the webcam on top and a smart-cropped screen region on bottom (uses Sobel edge density to find the most visually interesting area)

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
