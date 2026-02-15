"""Configuration constants for the AI Video Repurposer."""

import os

from dotenv import load_dotenv

load_dotenv()

# --- API Settings ---
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
WHISPER_MODEL = "whisper-1"
GPT_MODEL = "gpt-5.2"

# --- Output Frame ---
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
OUTPUT_FPS = 30

# --- Clip Constraints ---
MIN_CLIP_DURATION = 15  # seconds
MAX_CLIP_DURATION = 60  # seconds

# --- Webcam Detection (motion + face verification) ---
WEBCAM_SAMPLE_DURATION = 5.0        # seconds to sample from video start
WEBCAM_SAMPLE_EVERY_N = 3           # process every Nth frame
WEBCAM_VARIANCE_THRESHOLD = 10.0    # pixel variance threshold for "motion"
WEBCAM_MIN_AREA_FRACTION = 0.003    # min candidate = 0.3% of frame
WEBCAM_MAX_AREA_FRACTION = 0.25     # max candidate = 25% of frame
WEBCAM_DILATE_KERNEL_SIZE = 51      # dilation kernel to connect motion fragments
WEBCAM_DILATE_ITERATIONS = 2        # dilation passes
WEBCAM_CLOSE_KERNEL_SIZE = 31       # morphological close kernel
WEBCAM_OPEN_KERNEL_SIZE = 21        # morphological open kernel
WEBCAM_FACE_MODEL = "blaze_face_short_range.tflite"
WEBCAM_FACE_MIN_CONFIDENCE = 0.5    # MediaPipe face detection threshold
WEBCAM_CORNER_TOLERANCE = 30        # max px from frame edge to count as anchored
WEBCAM_CORNER_MIN_SCORE = 0.3       # minimum corner score to be "anchored"

# --- Whisper ---
WHISPER_MAX_FILE_SIZE_MB = 25

# --- Moment Detection ---
EMBEDDING_MODEL = "text-embedding-3-small"
MOMENT_TOP_K = 10  # number of candidate segments to retrieve before GPT selection

# --- Default Prompt ---
DEFAULT_MOMENT_PROMPT = (
    "Find the most engaging and interesting moment in this video — "
    "something that would work well as a standalone short clip."
)

# --- Output Directory ---
DEFAULT_OUTPUT_DIR = "output"
