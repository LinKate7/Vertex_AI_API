
import logging
import os
from typing import Iterable, Optional

from youtube_transcript_api import YouTubeTranscriptApi

logger = logging.getLogger("youtube_transcript")

DEFAULT_LANGUAGE_PREFERENCES = (
    "uk",
    "uk-UA",
    "ukrainian",
    "en",
    "en-US",
)


def _preferred_languages() -> list[str]:
    raw_languages = os.getenv("YOUTUBE_TRANSCRIPT_LANGUAGES", "")
    if not raw_languages.strip():
        return list(DEFAULT_LANGUAGE_PREFERENCES)
    return [language.strip() for language in raw_languages.split(",") if language.strip()]


def _fetch_transcript_candidate(candidate) -> Optional[list[dict]]:
    transcript = candidate.fetch()
    if hasattr(transcript, "to_raw_data"):
        return transcript.to_raw_data()
    return transcript


def _first_fetchable(candidates: Iterable) -> Optional[list[dict]]:
    for candidate in candidates:
        try:
            transcript = _fetch_transcript_candidate(candidate)
            if transcript:
                logger.info(
                    "Fetched transcript candidate language=%s generated=%s.",
                    getattr(candidate, "language_code", "unknown"),
                    getattr(candidate, "is_generated", "unknown"),
                )
                return transcript
        except Exception as exc:
            logger.warning(
                "Failed to fetch transcript candidate language=%s: %s",
                getattr(candidate, "language_code", "unknown"),
                exc,
            )
    return None

def extract_video_id(url: str) -> str:
    import re
    patterns = [
        r"youtu\.be/([\w-]{11})",
        r"youtube\.com/watch\?v=([\w-]{11})",
        r"youtube\.com/embed/([\w-]{11})",
        r"youtube\.com/v/([\w-]{11})"
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def get_transcript_from_youtube(url: str):
    video_id = extract_video_id(url)
    if not video_id:
        logger.error(f"Invalid YouTube URL: {url}")
        return None
    preferred_languages = _preferred_languages()
    try:
        ytt_api = YouTubeTranscriptApi()
        try:
            fetched_transcript = ytt_api.fetch(video_id, languages=preferred_languages)
            transcript = (
                fetched_transcript.to_raw_data()
                if hasattr(fetched_transcript, "to_raw_data")
                else fetched_transcript
            )
            if transcript:
                logger.info(
                    "Fetched transcript for video %s using preferred languages %s.",
                    video_id,
                    preferred_languages,
                )
                return transcript
        except Exception as exc:
            logger.info(
                "Direct transcript fetch failed for video %s with preferred languages %s: %s",
                video_id,
                preferred_languages,
                exc,
            )

        transcript_list = ytt_api.list(video_id)

        try:
            matching_transcript = transcript_list.find_transcript(preferred_languages)
            transcript = _fetch_transcript_candidate(matching_transcript)
            if transcript:
                logger.info(
                    "Fetched listed transcript for video %s in language %s.",
                    video_id,
                    getattr(matching_transcript, "language_code", "unknown"),
                )
                return transcript
        except Exception as exc:
            logger.info(
                "No listed transcript matched preferred languages for video %s: %s",
                video_id,
                exc,
            )

        try:
            generated_transcript = transcript_list.find_generated_transcript(preferred_languages)
            transcript = _fetch_transcript_candidate(generated_transcript)
            if transcript:
                logger.info(
                    "Fetched generated transcript for video %s in language %s.",
                    video_id,
                    getattr(generated_transcript, "language_code", "unknown"),
                )
                return transcript
        except Exception as exc:
            logger.info(
                "No generated transcript matched preferred languages for video %s: %s",
                video_id,
                exc,
            )

        transcript = _first_fetchable(transcript_list)
        if transcript:
            logger.info(
                "Fetched fallback transcript for video %s after scanning available tracks.",
                video_id,
            )
            return transcript

        logger.warning("No transcript tracks were fetchable for video %s.", video_id)
        return None
    except Exception as e:
        logger.error(f"Error fetching transcript for video {video_id}: {e}")
        return None
