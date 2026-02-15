"""Audio extraction and transcription via OpenAI."""

import json
import os
import tempfile

from moviepy import VideoFileClip, AudioFileClip
from openai import OpenAI

import config


def extract_audio(video_path: str) -> str:
    """Extract audio from video as an MP3 file.

    Returns:
        Path to the temporary MP3 file.
    """
    print("[INFO] Extracting audio from video...")
    clip = VideoFileClip(video_path)
    temp_path = os.path.join(tempfile.gettempdir(), "repurpose_audio.mp3")
    clip.audio.write_audiofile(temp_path, logger=None)
    clip.close()
    print(f"[INFO] Audio extracted to {temp_path}")
    return temp_path


def transcribe(video_path: str, output_dir: str = config.DEFAULT_OUTPUT_DIR) -> dict:
    """Extract audio and transcribe using OpenAI API.

    Returns:
        Dict with 'text' (full transcript) and 'segments' (list of
        segment dicts with 'start', 'end', 'text' keys).
    """
    audio_path = extract_audio(video_path)
    file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)

    client = OpenAI(api_key=config.OPENAI_API_KEY)

    if file_size_mb <= config.WHISPER_MAX_FILE_SIZE_MB:
        result = _transcribe_file(client, audio_path)
    else:
        print(f"[INFO] Audio file is {file_size_mb:.1f}MB, splitting into chunks...")
        result = _transcribe_chunked(client, audio_path)

    # Clean up temp audio
    os.remove(audio_path)

    segment_count = len(result.get("segments", []))
    print(f"[INFO] Transcription complete: {segment_count} segments")

    # Export transcript to file
    _export_transcript(result, output_dir)

    return result


def _transcribe_file(client: OpenAI, audio_path: str) -> dict:
    """Transcribe a single audio file."""
    print(f"[INFO] Sending audio to {config.WHISPER_MODEL}...")
    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model=config.WHISPER_MODEL,
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["segment", "word"],
        )

    # Try segments first, then words, then fall back to empty
    segments = []
    if hasattr(response, "segments") and response.segments:
        for s in response.segments:
            segments.append({"start": s.start, "end": s.end, "text": s.text})
        print(f"[INFO] Got {len(segments)} segments with timestamps")
    elif hasattr(response, "words") and response.words:
        segments = _words_to_segments(response.words)
        print(f"[INFO] Built {len(segments)} segments from {len(response.words)} words")
    else:
        print("[WARN] No segments or words returned by transcription model")

    return {
        "text": response.text,
        "segments": segments,
    }


def _words_to_segments(words: list, segment_duration: float = 10.0) -> list[dict]:
    """Group words into segments of roughly segment_duration seconds."""
    if not words:
        return []

    segments = []
    current_start = words[0].start
    current_texts = []

    for word in words:
        current_texts.append(word.word)
        if word.end - current_start >= segment_duration:
            segments.append({
                "start": current_start,
                "end": word.end,
                "text": " ".join(current_texts),
            })
            current_texts = []
            current_start = word.end

    # Don't forget the last segment
    if current_texts:
        segments.append({
            "start": current_start,
            "end": words[-1].end,
            "text": " ".join(current_texts),
        })

    return segments


def _transcribe_chunked(client: OpenAI, audio_path: str) -> dict:
    """Split audio into chunks and transcribe each, then merge results."""
    audio_clip = AudioFileClip(audio_path)
    duration = audio_clip.duration

    # Split into ~20MB chunks based on duration ratio
    file_size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    chunk_duration = duration * (config.WHISPER_MAX_FILE_SIZE_MB * 0.9 / file_size_mb)

    all_segments = []
    full_text_parts = []
    offset = 0.0

    chunk_idx = 0
    while offset < duration:
        chunk_end = min(offset + chunk_duration, duration)
        chunk_path = os.path.join(
            tempfile.gettempdir(), f"repurpose_chunk_{chunk_idx}.mp3"
        )

        # Extract chunk
        chunk = audio_clip.subclipped(offset, chunk_end)
        chunk.write_audiofile(chunk_path, logger=None)
        chunk.close()

        print(f"[INFO] Transcribing chunk {chunk_idx + 1} "
              f"({offset:.0f}s - {chunk_end:.0f}s)...")

        result = _transcribe_file(client, chunk_path)
        os.remove(chunk_path)

        full_text_parts.append(result["text"])
        for seg in result["segments"]:
            all_segments.append({
                "start": seg["start"] + offset,
                "end": seg["end"] + offset,
                "text": seg["text"],
            })

        offset = chunk_end
        chunk_idx += 1

    audio_clip.close()

    return {
        "text": " ".join(full_text_parts),
        "segments": all_segments,
    }


def _export_transcript(result: dict, output_dir: str) -> None:
    """Save the transcript to a text file for review."""
    os.makedirs(output_dir, exist_ok=True)
    transcript_path = os.path.join(output_dir, "transcript.txt")

    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write("=== FULL TRANSCRIPT ===\n\n")
        f.write(result["text"])
        f.write("\n\n=== SEGMENTS WITH TIMESTAMPS ===\n\n")
        for seg in result["segments"]:
            start = _format_time(seg["start"])
            end = _format_time(seg["end"])
            f.write(f"[{start} - {end}] {seg['text'].strip()}\n")

    print(f"[INFO] Transcript saved to {transcript_path}")


def _format_time(seconds: float) -> str:
    """Format seconds as MM:SS.s"""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}"
