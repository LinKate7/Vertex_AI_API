import logging
import os
import re
import tempfile
from typing import Dict, List, Optional

import vertexai
from dotenv import load_dotenv
from vertexai import rag

logger = logging.getLogger("semantic_search")

load_dotenv()

GOOGLE_CLOUD_PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT_ID")
VERTEX_AI_LOCATION = os.getenv("VERTEX_AI_LOCATION", "europe-west3")
VERTEX_RAG_CORPUS = os.getenv("VERTEX_RAG_CORPUS")
VERTEX_RAG_CORPUS_DISPLAY_NAME = os.getenv("VERTEX_RAG_CORPUS_DISPLAY_NAME", "youtube-transcripts")
VERTEX_RAG_SIMILARITY_THRESHOLD = float(os.getenv("VERTEX_RAG_SIMILARITY_THRESHOLD", "0.6"))
VERTEX_RAG_TOP_K = int(os.getenv("VERTEX_RAG_TOP_K", "1"))
VERTEX_RAG_CHUNK_SIZE = int(os.getenv("VERTEX_RAG_CHUNK_SIZE", "320"))
VERTEX_RAG_CHUNK_OVERLAP = int(os.getenv("VERTEX_RAG_CHUNK_OVERLAP", "60"))

_VERTEX_INITIALIZED = False
_TIMESTAMP_RE = re.compile(r"\[(\d{2}):(\d{2})(?::(\d{2}))?\]")


def init_vertex_ai() -> None:
    """Initialize the Vertex AI SDK once per process."""
    global _VERTEX_INITIALIZED
    if _VERTEX_INITIALIZED:
        return
    if not GOOGLE_CLOUD_PROJECT_ID:
        raise RuntimeError("GOOGLE_CLOUD_PROJECT_ID is not set.")
    vertexai.init(project=GOOGLE_CLOUD_PROJECT_ID, location=VERTEX_AI_LOCATION)
    _VERTEX_INITIALIZED = True


def normalize_resource_id(resource_name: str) -> str:
    """Return the trailing resource id from a full Vertex resource name."""
    return resource_name.rsplit("/", 1)[-1]


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def transcript_to_rag_text(transcript: List[Dict]) -> str:
    """Serialize transcript entries with timestamps so retrieved chunks keep timing context."""
    lines = []
    for entry in transcript:
        text = " ".join(str(entry.get("text", "")).split())
        if not text:
            continue
        lines.append(f"[{format_timestamp(entry['start'])}] {text}")
    return "\n".join(lines)


def ensure_rag_corpus() -> str:
    """Return an existing RagCorpus name or create one on demand."""
    init_vertex_ai()
    if VERTEX_RAG_CORPUS:
        return VERTEX_RAG_CORPUS

    for corpus in rag.list_corpora():
        if getattr(corpus, "display_name", None) == VERTEX_RAG_CORPUS_DISPLAY_NAME:
            logger.info("Reusing RAG corpus %s.", corpus.name)
            return corpus.name

    logger.info("Creating RAG corpus %s.", VERTEX_RAG_CORPUS_DISPLAY_NAME)
    try:
        corpus = rag.create_corpus(display_name=VERTEX_RAG_CORPUS_DISPLAY_NAME)
    except Exception as exc:
        message = str(exc)
        if "allowlisted projects" in message or "capacity limitation" in message:
            raise RuntimeError(
                "Vertex AI RAG Engine is not available in region "
                f"{VERTEX_AI_LOCATION}. Set VERTEX_AI_LOCATION to a supported region "
                "such as europe-west3 or europe-west4, then try again."
            ) from exc
        raise RuntimeError(f"Failed to create Vertex RAG corpus: {message}") from exc
    return corpus.name


def get_existing_rag_file(corpus_name: str, display_name: str):
    """Find a previously uploaded RagFile by display name."""
    for rag_file in rag.list_files(corpus_name=corpus_name):
        if getattr(rag_file, "display_name", None) == display_name:
            return rag_file
    return None


def ensure_video_rag_file(video_id: str, transcript: List[Dict], corpus_name: str):
    """Upload the transcript once and reuse the RagFile on subsequent queries."""
    display_name = (
        f"{video_id}-cs{VERTEX_RAG_CHUNK_SIZE}-co{VERTEX_RAG_CHUNK_OVERLAP}.txt"
    )
    existing_file = get_existing_rag_file(corpus_name, display_name)
    if existing_file:
        logger.info("Reusing RAG file %s for video %s.", existing_file.name, video_id)
        return existing_file

    transcript_text = transcript_to_rag_text(transcript)
    if not transcript_text.strip():
        raise RuntimeError("Transcript is empty after formatting.")

    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=f"-{video_id}.txt",
            delete=False,
            encoding="utf-8",
        ) as temp_file:
            temp_file.write(transcript_text)
            temp_path = temp_file.name

        logger.info("Uploading transcript for video %s into Vertex RAG.", video_id)
        return rag.upload_file(
            corpus_name=corpus_name,
            path=temp_path,
            display_name=display_name,
            description=f"YouTube transcript for video {video_id}",
            transformation_config=rag.TransformationConfig(
                chunking_config=rag.ChunkingConfig(
                    chunk_size=VERTEX_RAG_CHUNK_SIZE,
                    chunk_overlap=VERTEX_RAG_CHUNK_OVERLAP,
                )
            ),
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def extract_start_from_text(text: str) -> Optional[float]:
    """Parse the first [MM:SS] or [HH:MM:SS] marker from retrieved text."""
    match = _TIMESTAMP_RE.search(text)
    if not match:
        return None
    return _timestamp_match_to_seconds(match)


def _timestamp_match_to_seconds(match: re.Match[str]) -> float:
    """Convert a timestamp regex match into seconds."""
    if match.group(3) is None:
        minutes = int(match.group(1))
        seconds = int(match.group(2))
        return float(minutes * 60 + seconds)

    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    return float(hours * 3600 + minutes * 60 + seconds)


def trim_to_first_timestamp(text: str) -> str:
    """Drop any leading partial sentence before the first timestamp marker."""
    match = _TIMESTAMP_RE.search(text)
    if not match:
        return " ".join(text.split())
    return " ".join(text[match.start():].split())


def _tokenize_for_overlap(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[\w']+", text.lower())
        if len(token) >= 3
    }


def _split_timestamped_segments(text: str) -> List[Dict]:
    """Split retrieved text into timestamped segments."""
    matches = list(_TIMESTAMP_RE.finditer(text))
    if not matches:
        return []

    segments = []
    for index, match in enumerate(matches):
        start = _timestamp_match_to_seconds(match)
        next_match = matches[index + 1] if index + 1 < len(matches) else None
        segment_text = text[match.end() : next_match.start() if next_match else len(text)]
        segment_text = " ".join(segment_text.split())
        if not segment_text:
            continue
        segments.append(
            {
                "start": start,
                "end": _timestamp_match_to_seconds(next_match) if next_match else start,
                "text": segment_text,
            }
        )
    return segments


def _pick_best_segment_for_query(text: str, query: str) -> Optional[Dict]:
    """
    Pick the segment whose wording overlaps most with the user's query.
    This produces a tighter timestamp than the start of the whole retrieved chunk.
    """
    segments = _split_timestamped_segments(text)
    if not segments:
        return None

    query_tokens = _tokenize_for_overlap(query)
    if not query_tokens:
        return segments[0]

    best_segment = segments[0]
    best_score = -1.0
    for segment in segments:
        segment_tokens = _tokenize_for_overlap(segment["text"])
        overlap = len(query_tokens & segment_tokens)
        if overlap == 0:
            score = 0.0
        else:
            score = overlap / max(len(query_tokens), 1)
        if score > best_score:
            best_score = score
            best_segment = segment
    return best_segment


def find_top_chunks(query: str, transcript: List[Dict], video_id: str) -> Optional[Dict]:
    """
    Retrieve the single best matching transcript chunk through Vertex AI managed retrieval.
    Returns None when no suitable context is found.
    """
    logger.info("Finding best chunk for query with Vertex RAG.")
    if not transcript:
        logger.info("No transcript provided for semantic search.")
        return None

    corpus_name = ensure_rag_corpus()
    rag_file = ensure_video_rag_file(video_id, transcript, corpus_name)
    rag_file_id = normalize_resource_id(rag_file.name)

    retrieval_config = rag.RagRetrievalConfig(
        top_k=1,
        filter=rag.Filter(vector_similarity_threshold=VERTEX_RAG_SIMILARITY_THRESHOLD),
    )
    response = rag.retrieval_query(
        text=query,
        rag_resources=[rag.RagResource(rag_corpus=corpus_name, rag_file_ids=[rag_file_id])],
        rag_retrieval_config=retrieval_config,
    )

    contexts = list(getattr(getattr(response, "contexts", None), "contexts", []) or [])
    if not contexts:
        logger.info(
            "Vertex RAG returned no contexts above similarity threshold %.3f.",
            VERTEX_RAG_SIMILARITY_THRESHOLD,
        )
        return None

    context = contexts[0]
    score = getattr(context, "score", None)
    text = trim_to_first_timestamp(getattr(context, "text", "").strip())
    best_segment = _pick_best_segment_for_query(text, query)
    start = best_segment["start"] if best_segment else extract_start_from_text(text)
    end = best_segment["end"] if best_segment else start
    logger.info(
        "Retrieved best context score=%s source=%s text=%r",
        f"{score:.3f}" if isinstance(score, (int, float)) else score,
        getattr(context, "source_display_name", None) or getattr(context, "source_uri", None),
        text[:160],
    )
    return {
        "text": text,
        "score": score,
        "start": start if start is not None else 0.0,
        "end": end if end is not None else 0.0,
        "source_display_name": getattr(context, "source_display_name", None),
    }
