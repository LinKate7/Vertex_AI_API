


import os
import logging
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from youtube_transcript import extract_video_id, get_transcript_from_youtube
from semantic_search import find_top_chunks
from summarization import summarize_text

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bot")

load_dotenv()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Welcome! Send me a YouTube link and your question, and I'll find the most relevant part of the video for you."
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Send a YouTube video link and your question in one message. Example:\nhttps://youtu.be/xyz123\nWhere do they explain OAuth tokens?"
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text.strip()
    import re
    url_match = re.search(r'(https?://[\w./?=&%-]+)', text)
    if not url_match:
        await update.message.reply_text("Please send a YouTube link and your question in one message.")
        return
    url = url_match.group(1)
    video_id = extract_video_id(url)
    query = text.replace(url, '').strip()
    if not query:
        await update.message.reply_text("Please include your question after the YouTube link.")
        return
    if not video_id:
        await update.message.reply_text("Could not read the YouTube video ID from that link.")
        return
    await update.message.reply_text("Fetching transcript...")
    transcript = get_transcript_from_youtube(url)
    if not transcript:
        await update.message.reply_text("No transcript found for this video.")
        return
    await update.message.reply_text("Indexing transcript and searching with Vertex AI...")
    try:
        top_chunk = find_top_chunks(query, transcript, video_id=video_id)
    except Exception as exc:
        logger.exception("Search failed for video %s.", video_id)
        await update.message.reply_text(f"Search setup failed: {exc}")
        return
    if not top_chunk:
        await update.message.reply_text("No relevant fragment found in the transcript.")
        return
    summary = summarize_text(top_chunk['text'])
    start_min = int(top_chunk['start'] // 60)
    start_sec = int(top_chunk['start'] % 60)
    timestamp = f"{start_min:02d}:{start_sec:02d}"
    msg = f"Best result (at {timestamp}):\n{summary}\n---\nFragment: {top_chunk['text']}"
    await update.message.reply_text(msg)

def main():
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    logger.info("Bot started. Waiting for messages...")
    application.run_polling()

if __name__ == "__main__":
    main()
