
import os
import logging
import time
from vertexai.preview.generative_models import GenerativeModel
import vertexai
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("summarization")

load_dotenv()

GOOGLE_CLOUD_PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT_ID")
VERTEX_AI_LOCATION = os.getenv("VERTEX_AI_LOCATION", "us-central1")
VERTEX_AI_MODEL_NAME = os.getenv("VERTEX_AI_MODEL_NAME", "gemini-1.0-pro")
vertexai.init(project=GOOGLE_CLOUD_PROJECT_ID, location=VERTEX_AI_LOCATION)

def summarize_text(text: str, system_prompt: str = None) -> str:
    """
    Summarize a transcript fragment using Vertex AI Gemini model.
    Retries on 429 errors with exponential backoff.
    """
    max_retries = 5
    delay = 2.0
    for attempt in range(max_retries):
        if attempt > 0:
            logger.info(f"Retrying summarization ({attempt+1}/{max_retries}) after {delay:.1f}s...")
            time.sleep(delay)
            delay *= 2
        try:
            logger.info("Summarizing transcript fragment.")
            logger.debug(f"Text (first 100 chars): {text[:100]}")
            model = GenerativeModel(VERTEX_AI_MODEL_NAME)
            prompt = system_prompt or (
                "Summarize the following transcript fragment in 1-2 sentences. "
                "Respond in the same language as the fragment. Preserve names, terminology, "
                "and Ukrainian spelling when present."
            )
            full_prompt = f"{prompt}\n{text}"
            logger.debug(f"Prompt: {full_prompt[:120]}...")
            response = model.generate_content(full_prompt)
            try:
                summary = response.candidates[0].content.parts[0].text.strip()
            except Exception as parse_err:
                logger.error(f"Failed to parse Gemini response: {parse_err}")
                return "[Summarization failed: could not parse model response]"
            logger.info("Summary generated.")
            logger.debug(f"Summary: {summary}")
            return summary
        except Exception as e:
            if "429" in str(e) or "Resource exhausted" in str(e):
                logger.warning(f"429 Resource exhausted: {e}")
                continue
            logger.error(f"Summarization error: {e}")
            return f"[Summarization failed: {e}]"
    logger.error("Max retries exceeded for summarization (429 errors)")
    return "[Summarization failed: too many requests (429)]"
