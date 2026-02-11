"""GPT-based moment/clip detection from transcript."""

import json

from openai import OpenAI

import config


def find_moment(
    transcript: dict,
    prompt: str,
    video_duration: float,
    min_duration: float = config.MIN_CLIP_DURATION,
    max_duration: float = config.MAX_CLIP_DURATION,
) -> dict:
    """Use GPT to find the best clip moment matching the user's prompt.

    Args:
        transcript: Dict with 'text' and 'segments' from transcription.
        prompt: User's description of what to find.
        video_duration: Total video duration in seconds.
        min_duration: Minimum clip duration in seconds.
        max_duration: Maximum clip duration in seconds.

    Returns:
        Dict with 'title', 'start', 'end', 'reason' keys.
    """
    # Format transcript for the GPT prompt
    # Use segments if available, otherwise fall back to full text
    if transcript["segments"]:
        formatted_segments = _format_segments(transcript["segments"])
    else:
        formatted_segments = transcript["text"]
        print("[WARN] No timestamped segments available, using full text. "
              "Timestamps in the result may be approximate.")

    system_message = f"""You are a video editor AI. You analyze video transcripts to find specific moments matching the user's request.

Given a transcript with timestamps, find the SINGLE BEST moment that DIRECTLY matches what the user asked for.

CRITICAL RULES:
- You MUST find the part of the transcript that specifically matches the user's request. Do NOT default to the introduction or beginning of the video.
- The clip MUST be between {min_duration} and {max_duration} seconds long.
- Start and end times must align with natural speech boundaries (sentence starts/ends).
- The moment should be self-contained and make sense without additional context.
- If the user asks for "the part where I explain X", find where X is actually discussed in the transcript — look for keywords and topic matches, NOT just the first segment.

Respond with ONLY valid JSON in this exact format:
{{
    "title": "short_descriptive_title_for_filename",
    "start": <start_time_in_seconds>,
    "end": <end_time_in_seconds>,
    "reason": "quote the specific words from the transcript that prove this is the right moment"
}}

The title should be lowercase with underscores, suitable for a filename (no spaces or special characters)."""

    user_message = f"""Here is the full transcript with timestamps:

{formatted_segments}

User's request: {prompt}

IMPORTANT: Search through the ENTIRE transcript to find where this topic is specifically discussed. Do NOT pick the introduction or beginning unless that is genuinely where the topic appears. Find the single best moment (between {min_duration}s and {max_duration}s) that matches this request."""

    client = OpenAI(api_key=config.OPENAI_API_KEY)

    print("[INFO] Asking GPT to find the best moment...")
    response = client.chat.completions.create(
        model=config.GPT_MODEL,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )

    raw = response.choices[0].message.content
    moment = json.loads(raw)

    # Validate timestamps
    moment["start"] = max(0, float(moment["start"]))
    moment["end"] = min(video_duration, float(moment["end"]))

    duration = moment["end"] - moment["start"]
    if duration < min_duration:
        moment["end"] = min(moment["start"] + min_duration, video_duration)
    if duration > max_duration:
        moment["end"] = moment["start"] + max_duration

    print(f"[INFO] Found moment: \"{moment['title']}\" "
          f"({moment['start']:.1f}s - {moment['end']:.1f}s)")
    print(f"[INFO] Reason: {moment['reason']}")

    return moment


def _format_segments(segments: list[dict]) -> str:
    """Format transcript segments as [MM:SS.s - MM:SS.s] \"text...\" """
    lines = []
    for seg in segments:
        start = _format_time(seg["start"])
        end = _format_time(seg["end"])
        lines.append(f'[{start} - {end}] "{seg["text"].strip()}"')
    return "\n".join(lines)


def _format_time(seconds: float) -> str:
    """Format seconds as MM:SS.s"""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}"
