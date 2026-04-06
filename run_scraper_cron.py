#!/usr/bin/env python
"""
Standalone crawler script for use with cron / Windows Task Scheduler.

This script initialises the same chunker, vector store, and PDF processor
that the server uses, runs one full crawl cycle, and exits.

Usage (Linux cron — daily at 02:00):
    0 2 * * * cd /path/to/PolicyPilot && /path/to/venv/bin/python run_scraper_cron.py

Usage (Windows Task Scheduler):
    Program/script: C:\\path\\to\\venv\\Scripts\\python.exe
    Arguments:      C:\\path\\to\\PolicyPilot\\run_scraper_cron.py
    Start in:       C:\\path\\to\\PolicyPilot
"""

import logging
import sys

# ── Logging (stdout so cron can capture output) ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("scraper_cron")

# ── Reuse the same settings, chunker, store, and PDF processor ──
from config import get_settings
from chunking import TextChunker
from vector_store import VectorStore
from ingestion import PDFProcessor
from scraper_updater import ScraperUpdater


def main():
    settings = get_settings()

    text_chunker = TextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    vector_store = VectorStore(settings.persist_directory)
    pdf_processor = PDFProcessor()

    updater = ScraperUpdater(
        vector_store=vector_store,
        text_chunker=text_chunker,
        pdf_processor=pdf_processor,
        target_urls=settings.scraper_urls,
        allowed_domains=settings.crawler_allowed_domains,
        max_depth=settings.crawler_max_depth,
        max_pages_per_domain=settings.crawler_max_pages_per_domain,
        request_delay=settings.crawler_request_delay,
        max_retries=settings.crawler_max_retries,
        request_timeout=settings.scraper_request_timeout,
        respect_robots=settings.crawler_respect_robots,
        path_preferences=settings.crawler_path_preferences,
        state_file=settings.crawler_state_file,
        pdf_temp_dir=settings.crawler_pdf_temp_dir,
        user_agent=settings.scraper_user_agent,
    )

    logger.info("Starting standalone crawl run …")
    results = updater.run()

    logger.info(
        f"Done — {results['pages_crawled']} pages, "
        f"{results['pdfs_processed']} PDFs, "
        f"{results['chunks_upserted']} chunks upserted in "
        f"{results['elapsed_seconds']}s"
    )

    if results["errors"] > 0:
        logger.warning(f"{results['errors']} error(s) during crawl — see logs above")

    if results["chunks_upserted"] == 0:
        logger.error("No data collected — exiting with failure")
        sys.exit(1)


if __name__ == "__main__":
    main()
