"""Moment/clip detection from transcript using embedding retrieval + GPT selection."""

import json

import numpy as np
from openai import OpenAI

import config


def find_moment(
    transcript: dict,
    prompt: str,
    video_duration: float,
    min_duration: float = config.MIN_CLIP_DURATION,
    max_duration: float = config.MAX_CLIP_DURATION,
) -> dict:
    """Use embedding search + GPT to find the best clip moment matching the prompt.

    Pipeline:
      1. Embed all transcript segments + user prompt
      2. Cosine similarity to find top-K most relevant segments
      3. Send only the top-K candidates (sorted by timestamp) to GPT
      4. GPT picks the best start/end time range

    Args:
        transcript: Dict with 'text' and 'segments' from transcription.
        prompt: User's description of what to find.
        video_duration: Total video duration in seconds.
        min_duration: Minimum clip duration in seconds.
        max_duration: Maximum clip duration in seconds.

    Returns:
        Dict with 'title', 'start', 'end', 'reason' keys.
    """
    client = OpenAI(api_key=config.OPENAI_API_KEY)

    segments = transcript.get("segments", [])

    if segments:
        # Stage 1: Retrieve top-K candidates via embedding similarity
        candidates = _retrieve_top_k(client, segments, prompt, config.MOMENT_TOP_K)
        formatted_candidates = _format_segments(candidates)
        print(f"[INFO] Retrieved {len(candidates)} candidate segments via embedding search")
    else:
        formatted_candidates = transcript["text"]
        print("[WARN] No timestamped segments available, using full text. "
              "Timestamps in the result may be approximate.")

    # Stage 2: GPT selection from candidates
    system_message = f"""You are an expert video editor AI. You receive a set of PRE-FILTERED transcript segments that are the most relevant to the user's request.

Your task is to select the best continuous time range for a video clip from these candidates.

INSTRUCTIONS:
1. The candidates are already sorted by timestamp. Look for consecutive segments that together form a complete, coherent explanation of the requested topic.
2. The clip MUST be between {min_duration} and {max_duration} seconds.
3. Set the start time at the beginning of the first relevant segment and the end time at the end of the last relevant segment.
4. Avoid starting mid-sentence. Include enough context for the clip to be self-contained.

Respond with ONLY valid JSON in this format:
{{
    "title": "short_snake_case_filename",
    "start": <float_seconds>,
    "end": <float_seconds>,
    "reason": "concise explanation of why this segment best matches the request"
}}"""

    user_message = f"""Here are the most relevant transcript segments (sorted by timestamp):

{formatted_candidates}

---
USER REQUEST: "{prompt}"
---

Select the best continuous time range (between {min_duration}s and {max_duration}s) from the candidates above.
"""

    print("[INFO] Asking GPT to select the best moment from candidates...")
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


# ---------------------------------------------------------------------------
# Embedding retrieval helpers
# ---------------------------------------------------------------------------

def _retrieve_top_k(
    client: OpenAI,
    segments: list[dict],
    prompt: str,
    top_k: int,
) -> list[dict]:
    """Retrieve the top-K most relevant segments using embedding cosine similarity.

    Returns segments sorted by timestamp (ascending).
    """
    # Filter out segments with empty text (the embeddings API rejects empty strings)
    valid_mask = []
    texts = []
    for seg in segments:
        t = seg["text"].strip()
        if t:
            valid_mask.append(True)
            texts.append(t)
        else:
            valid_mask.append(False)

    # Build a mapping from valid-index back to original-index
    valid_to_orig = [i for i, v in enumerate(valid_mask) if v]

    # Embed in batches to avoid API token limits
    BATCH_SIZE = 100
    all_texts = texts + [prompt]
    print(f"[INFO] Embedding {len(texts)} segments + query...")
    all_embeddings: list[list[float]] = []
    for i in range(0, len(all_texts), BATCH_SIZE):
        batch = all_texts[i : i + BATCH_SIZE]
        response = client.embeddings.create(
            model=config.EMBEDDING_MODEL,
            input=batch,
        )
        all_embeddings.extend([item.embedding for item in response.data])

    # Extract vectors
    segment_vectors = np.array(all_embeddings[:-1])  # all except last
    query_vector = np.array(all_embeddings[-1])       # last one is the prompt

    # Normalize for cosine similarity
    segment_norms = np.linalg.norm(segment_vectors, axis=1, keepdims=True)
    segment_vectors = segment_vectors / segment_norms
    query_vector = query_vector / np.linalg.norm(query_vector)

    # Cosine similarity
    similarities = segment_vectors @ query_vector
    top_valid_indices = np.argsort(similarities)[-top_k:][::-1]  # descending

    # Map back to original segment indices
    top_indices = [valid_to_orig[vi] for vi in top_valid_indices]

    # Log top matches
    for rank, idx in enumerate(top_indices):
        t = _format_time(segments[idx]["start"])
        score = similarities[top_valid_indices[rank]]
        preview = segments[idx]["text"].strip()[:60]
        print(f"  #{rank + 1} [{t}] (score={score:.3f}) {preview}...")

    # Expand: include neighboring segments (±NEIGHBOR_WINDOW) around each hit
    # This ensures multi-segment explanations aren't cut off
    neighbor_window = 2
    expanded_indices = set()
    for idx in top_indices:
        for offset in range(-neighbor_window, neighbor_window + 1):
            neighbor = idx + offset
            if 0 <= neighbor < len(segments):
                expanded_indices.add(neighbor)

    print(f"[INFO] Expanded {len(top_indices)} hits → {len(expanded_indices)} segments (±{neighbor_window} neighbors)")

    # Sort by timestamp before returning to GPT
    sorted_indices = sorted(expanded_indices, key=lambda i: segments[i]["start"])
    return [segments[i] for i in sorted_indices]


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
