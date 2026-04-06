"""
MyScheme.gov.in API Scraper
============================

Fetches scheme data directly from the myscheme.gov.in backend API
(https://api.myscheme.gov.in/search/v6/schemes) and upserts it into
ChromaDB.

Key features
------------
* Uses the official (undocumented-but-public) API with the browser-native
  x-api-key — no JavaScript rendering needed.
* Incremental: tracks already-scraped slugs in ``myscheme_state.json`` and
  skips them on subsequent runs → safe to re-run without duplicate data.
* Deterministic chunk IDs: SHA-256(url|chunk_index) → upsert idempotent.
* Rich text: combines schemeName, briefDescription, detailedDescription,
  eligibilityCriteria, benefits, applicationProcess into one crawl text.
* CLI: run ``python myscheme_scraper.py`` to start / resume scraping.
  Pass ``--reset`` to clear state and re-scrape everything.
  Pass ``--limit N`` to scrape at most N new schemes (useful for testing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

import requests

from chunking import TextChunker
from vector_store import VectorStore

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("myscheme_scraper")

# ── API constants ─────────────────────────────────────────────────────────────
API_BASE = "https://api.myscheme.gov.in"
SEARCH_URL = f"{API_BASE}/search/v6/schemes"
DETAIL_URL = f"{API_BASE}/schemes/v6/public/schemes"

# Public browser key embedded in the myscheme.gov.in frontend.
# This is the same key the website's own JS uses when you visit it in a browser.
API_KEY = "tYTy5eEhlu9rFjyxuCr7ra7ACp4dv1RH8gWuHTDc"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.myscheme.gov.in",
    "Referer": "https://www.myscheme.gov.in/",
    "x-api-key": API_KEY,
}

PAGE_SIZE = 50          # schemes per search page
REQUEST_DELAY = 1.0     # seconds between API calls (be polite)
MAX_RETRIES = 3

STATE_FILE = "myscheme_state.json"


# ── helpers ───────────────────────────────────────────────────────────────────

def _chunk_id(slug: str, chunk_index: int) -> str:
    key = f"myscheme|{slug}|{chunk_index}"
    return hashlib.sha256(key.encode()).hexdigest()


def _safe_get(url: str, params: Optional[Dict] = None) -> Optional[requests.Response]:
    """GET with retry + exponential backoff."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=20)
            if resp.status_code == 200:
                return resp
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < MAX_RETRIES:
                wait = 2 ** attempt
                logger.warning(f"[RETRY] {resp.status_code} for {url}, waiting {wait}s")
                time.sleep(wait)
                continue
            logger.error(f"[ERROR] {resp.status_code} for {url}: {resp.text[:200]}")
            return None
        except requests.RequestException as exc:
            if attempt < MAX_RETRIES:
                wait = 2 ** attempt
                logger.warning(f"[RETRY] Request error: {exc}, waiting {wait}s")
                time.sleep(wait)
            else:
                logger.error(f"[ERROR] Failed after {MAX_RETRIES} retries: {exc}")
                return None
    return None


def _extract_text_nodes(node: Any) -> str:
    """Recursively extract plain text from Slate.js rich-text node trees."""
    if isinstance(node, str):
        return node.strip()
    if isinstance(node, list):
        return " ".join(_extract_text_nodes(n) for n in node).strip()
    if isinstance(node, dict):
        text = node.get("text", "")
        children = node.get("children", [])
        parts = []
        if text:
            parts.append(text.strip())
        if children:
            parts.append(_extract_text_nodes(children))
        return " ".join(p for p in parts if p).strip()
    return ""


# ── state management ──────────────────────────────────────────────────────────

class ScraperState:
    """Persist scraped slugs across runs so we never repeat work."""

    def __init__(self, state_file: str = STATE_FILE):
        self.state_file = state_file
        self._scraped: Set[str] = set()
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._scraped = set(data.get("scraped_slugs", []))
                logger.info(
                    f"[STATE] Loaded {len(self._scraped)} previously scraped slugs"
                )
            except Exception as exc:
                logger.warning(f"[STATE] Could not load state: {exc}, starting fresh")

    def save(self) -> None:
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "scraped_slugs": sorted(self._scraped),
                        "last_updated": datetime.utcnow().isoformat(),
                        "total_scraped": len(self._scraped),
                    },
                    f,
                    indent=2,
                )
        except Exception as exc:
            logger.error(f"[STATE] Failed to save: {exc}")

    def is_scraped(self, slug: str) -> bool:
        return slug in self._scraped

    def mark_scraped(self, slug: str) -> None:
        self._scraped.add(slug)

    def reset(self) -> None:
        self._scraped.clear()
        self.save()
        logger.info("[STATE] State reset — all slugs cleared")

    @property
    def count(self) -> int:
        return len(self._scraped)


# ── scheme text builder ───────────────────────────────────────────────────────

def build_scheme_text(slug: str, en: Dict[str, Any]) -> str:
    """
    Convert a scheme's ``en`` JSON object into a rich, searchable plain-text
    document that can be chunked and embedded.
    """
    parts: List[str] = []
    scheme_url = f"https://www.myscheme.gov.in/schemes/{slug}"

    basic = en.get("basicDetails", {}) or {}
    scheme_name = basic.get("schemeName", "") or ""
    short_title = basic.get("schemeShortTitle", "") or ""
    ministry_val = basic.get("nodalMinistryName", {}) or {}
    ministry = ministry_val.get("label", "") if isinstance(ministry_val, dict) else str(ministry_val)
    level_val = basic.get("level", {}) or {}
    level = level_val.get("label", "") if isinstance(level_val, dict) else str(level_val)
    open_date = basic.get("schemeOpenDate", "") or ""
    close_date = basic.get("schemeCloseDate", "") or ""
    tags = basic.get("tags", []) or []
    categories = [c.get("label", "") for c in (basic.get("schemeCategory", []) or [])]
    sub_cats = [s.get("label", "") for s in (basic.get("schemeSubCategory", []) or [])]
    target_bene = [t.get("label", "") for t in (basic.get("targetBeneficiaries", []) or [])]

    # Header block
    parts.append(f"Scheme Name: {scheme_name}")
    if short_title and short_title != scheme_name:
        parts.append(f"Short Title: {short_title}")
    parts.append(f"Source URL: {scheme_url}")
    if ministry:
        parts.append(f"Ministry / Department: {ministry}")
    if level:
        parts.append(f"Level: {level}")
    if open_date:
        parts.append(f"Scheme Open Date: {open_date}")
    if close_date:
        parts.append(f"Scheme Close Date: {close_date}")
    if categories:
        parts.append(f"Categories: {', '.join(categories)}")
    if sub_cats:
        parts.append(f"Sub-categories: {', '.join(sub_cats)}")
    if target_bene:
        parts.append(f"Target Beneficiaries: {', '.join(target_bene)}")
    if tags:
        parts.append(f"Tags: {', '.join(tags)}")

    # Scheme content
    content = en.get("schemeContent", {}) or {}
    brief = content.get("briefDescription", "") or ""
    if brief:
        parts.append(f"\nBrief Description:\n{brief.strip()}")

    # Prefer the pre-built markdown description if available
    detailed_md = content.get("detailedDescription_md", "") or ""
    if detailed_md:
        clean = re.sub(r"<br\s*/?>", "\n", detailed_md)
        clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
        parts.append(f"\nDetailed Description:\n{clean}")
    else:
        detailed_nodes = content.get("detailedDescription", []) or []
        if detailed_nodes:
            text = _extract_text_nodes(detailed_nodes)
            if text:
                parts.append(f"\nDetailed Description:\n{text}")

    # Benefits
    benefits_md = content.get("benefits_md", "") or ""
    benefits_nodes = content.get("benefits", []) or []
    if benefits_md:
        clean = re.sub(r"<br\s*/?>", "\n", benefits_md)
        parts.append(f"\nBenefits:\n{clean.strip()}")
    elif benefits_nodes:
        text = _extract_text_nodes(benefits_nodes)
        if text:
            parts.append(f"\nBenefits:\n{text}")

    # Eligibility
    criteria = en.get("eligibilityCriteria", {}) or {}
    elig_md = criteria.get("eligibilityDescription_md", "") or ""
    elig_nodes = criteria.get("eligibilityDescription", []) or []
    if elig_md:
        clean = re.sub(r"<br\s*/?>", "\n", elig_md)
        parts.append(f"\nEligibility Criteria:\n{clean.strip()}")
    elif elig_nodes:
        text = _extract_text_nodes(elig_nodes)
        if text:
            parts.append(f"\nEligibility Criteria:\n{text}")

    # Application process
    app_process = en.get("applicationProcess", []) or []
    if app_process:
        app_texts: List[str] = []
        for proc in app_process:
            if not isinstance(proc, dict):
                continue
            mode = proc.get("mode", "")
            url_link = proc.get("url", "")
            process_nodes = proc.get("process", []) or []
            proc_text = _extract_text_nodes(process_nodes)
            line = f"Mode: {mode}"
            if url_link:
                line += f" | Apply at: {url_link.strip()}"
            if proc_text:
                line += f"\n{proc_text}"
            app_texts.append(line)
        if app_texts:
            parts.append(f"\nApplication Process:\n" + "\n".join(app_texts))

    return "\n".join(parts)


# ── main scraper ──────────────────────────────────────────────────────────────

class MySchemeScraper:
    """
    Fetches all schemes from myscheme.gov.in API and upserts them to ChromaDB.

    Usage:
        scraper = MySchemeScraper()
        scraper.run(limit=None)   # scrape all new schemes
        scraper.run(limit=100)    # scrape at most 100 new schemes
    """

    def __init__(
        self,
        persist_dir: str = "db/",
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        state_file: str = STATE_FILE,
        request_delay: float = REQUEST_DELAY,
    ):
        self.vector_store = VectorStore(persist_dir)
        self.text_chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.state = ScraperState(state_file)
        self.delay = request_delay

        self.stats = {
            "schemes_found": 0,
            "schemes_skipped": 0,
            "schemes_scraped": 0,
            "chunks_upserted": 0,
            "errors": 0,
        }

    # ── public ──

    def run(self, limit: Optional[int] = None) -> Dict[str, Any]:
        """
        Main entry point. Fetches ALL slugs from the API, skips already-scraped
        ones, then fetches + upserts details for new ones.

        Args:
            limit: Maximum number of *new* schemes to scrape. None = unlimited.
        """
        logger.info("=" * 60)
        logger.info("MyScheme.gov.in API Scraper starting")
        logger.info(f"Already scraped: {self.state.count} schemes")
        if limit:
            logger.info(f"Limit: {limit} new schemes")
        logger.info("=" * 60)

        start = time.time()

        # Step 1: collect all slugs from the search API
        all_slugs = self._fetch_all_slugs()
        self.stats["schemes_found"] = len(all_slugs)
        logger.info(f"[SEARCH] Found {len(all_slugs)} total schemes on myscheme.gov.in")

        # Step 2: filter to only new slugs
        new_slugs = [s for s in all_slugs if not self.state.is_scraped(s)]
        self.stats["schemes_skipped"] = len(all_slugs) - len(new_slugs)
        logger.info(
            f"[SEARCH] {len(new_slugs)} new slugs to scrape "
            f"({self.stats['schemes_skipped']} already done)"
        )

        if limit:
            new_slugs = new_slugs[:limit]
            logger.info(f"[SEARCH] Applying limit: will scrape {len(new_slugs)} schemes")

        # Step 3: scrape each new scheme
        for i, slug in enumerate(new_slugs, 1):
            logger.info(f"[SCHEME] {i}/{len(new_slugs)} — {slug}")
            try:
                self._scrape_scheme(slug)
                self.state.mark_scraped(slug)
                self.stats["schemes_scraped"] += 1
            except Exception as exc:
                logger.error(f"[ERROR] Failed to scrape {slug}: {exc}", exc_info=True)
                self.stats["errors"] += 1

            # Save state periodically every 20 schemes
            if i % 20 == 0:
                self.state.save()
                logger.info(
                    f"[STATE] Progress saved — {self.stats['schemes_scraped']} scraped, "
                    f"{self.stats['chunks_upserted']} chunks"
                )

            time.sleep(self.delay)

        # Save final state
        self.state.save()

        elapsed = round(time.time() - start, 1)
        self.stats["elapsed_seconds"] = elapsed
        self.stats["total_in_state"] = self.state.count

        logger.info("=" * 60)
        logger.info(f"Scrape complete in {elapsed}s")
        logger.info(f"  Schemes found on site : {self.stats['schemes_found']}")
        logger.info(f"  Already scraped (skip) : {self.stats['schemes_skipped']}")
        logger.info(f"  Newly scraped          : {self.stats['schemes_scraped']}")
        logger.info(f"  Chunks upserted        : {self.stats['chunks_upserted']}")
        logger.info(f"  Errors                 : {self.stats['errors']}")
        logger.info(f"  Total in state file    : {self.stats['total_in_state']}")
        logger.info("=" * 60)

        return self.stats

    # ── private ──

    def _fetch_all_slugs(self) -> List[str]:
        """Page through the search API and collect every scheme slug."""
        slugs: List[str] = []
        offset = 0

        while True:
            params = {
                "lang": "en",
                "q": "[]",
                "from": offset,
                "size": PAGE_SIZE,
            }
            resp = _safe_get(SEARCH_URL, params=params)
            if not resp:
                logger.error(f"[SEARCH] Failed to fetch page at offset={offset}, stopping")
                break

            data = resp.json()
            summary = data.get("data", {}).get("summary", {})
            total = summary.get("total", 0)
            items = data.get("data", {}).get("hits", {}).get("items", [])

            if not items:
                break  # end of results

            for item in items:
                fields = item.get("fields", {}) if isinstance(item, dict) else {}
                slug = fields.get("slug", "")
                if slug:
                    slugs.append(slug)

            offset += PAGE_SIZE
            logger.debug(f"[SEARCH] Fetched {len(slugs)}/{total} slugs so far")

            if offset >= total:
                break

            time.sleep(self.delay * 0.5)  # shorter delay between list pages

        return slugs

    def _scrape_scheme(self, slug: str) -> None:
        """Fetch detail for one scheme slug and upsert its chunks."""
        resp = _safe_get(DETAIL_URL, params={"slug": slug, "lang": "en"})
        if not resp:
            raise RuntimeError(f"Detail fetch failed for {slug}")

        data = resp.json()
        scheme_data = data.get("data", {})
        en = scheme_data.get("en", {}) or {}

        if not en:
            logger.warning(f"[SCHEME] Empty 'en' block for {slug}, skipping")
            return

        # Build the rich text document
        text = build_scheme_text(slug, en)
        if not text or len(text.strip()) < 50:
            logger.warning(f"[SCHEME] Too little text for {slug}, skipping")
            return

        scheme_url = f"https://www.myscheme.gov.in/schemes/{slug}"

        # Extract metadata for storage
        basic = en.get("basicDetails", {}) or {}
        scheme_name = basic.get("schemeName", slug) or slug
        ministry_val = basic.get("nodalMinistryName", {}) or {}
        ministry = (
            ministry_val.get("label", "")
            if isinstance(ministry_val, dict)
            else str(ministry_val)
        )
        categories = [
            c.get("label", "")
            for c in (basic.get("schemeCategory", []) or [])
        ]

        # Chunk + upsert
        raw_chunks = self.text_chunker.split_text(text, source=scheme_url)
        if not raw_chunks:
            logger.warning(f"[SCHEME] No chunks produced for {slug}")
            return

        documents = []
        for i, chunk in enumerate(raw_chunks):
            documents.append({
                "text": chunk["text"],
                "id": _chunk_id(slug, i),
                "metadata": {
                    "source": scheme_url,
                    "url": scheme_url,
                    "title": scheme_name,
                    "document_name": scheme_name,
                    "slug": slug,
                    "ministry": ministry,
                    "categories": ", ".join(categories),
                    "data_source": "myscheme.gov.in",
                    "chunk_index": i,
                    "chunk_size": len(chunk["text"]),
                },
            })

        self.vector_store.upsert_documents(documents)
        self.stats["chunks_upserted"] += len(documents)
        logger.info(f"[SCHEME] Upserted {len(documents)} chunks for '{scheme_name}' ({slug})")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Incrementally scrape myscheme.gov.in and ingest into ChromaDB"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of NEW schemes to scrape (default: all)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear myscheme_state.json and re-scrape everything from scratch",
    )
    parser.add_argument(
        "--db-dir",
        default="db/",
        help="ChromaDB persist directory (default: db/)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=REQUEST_DELAY,
        help=f"Seconds between API calls (default: {REQUEST_DELAY})",
    )
    args = parser.parse_args()

    scraper = MySchemeScraper(
        persist_dir=args.db_dir,
        request_delay=args.delay,
    )

    if args.reset:
        logging.info("[CLI] --reset flag set, clearing state")
        scraper.state.reset()

    scraper.run(limit=args.limit)


if __name__ == "__main__":
    main()
