"""
Full Policy Crawler & ChromaDB Updater for PolicyPilot.

Crawls entire government websites using BFS, discovers and processes both
HTML pages and PDF documents, and upserts the results into ChromaDB.

Components
----------
* **RobotsChecker**   – robots.txt compliance
* **RateLimiter**     – polite per-domain request delays
* **RetryHandler**    – exponential backoff for 429/403/5xx
* **ChangeDetector**  – ETag / Last-Modified incremental crawling
* **URLNormalizer**   – dedup-safe URL canonicalization
* **LinkExtractor**   – internal link discovery with scope filtering
* **HTMLProcessor**   – title / headings / tables / paragraph extraction
* **PDFDownloader**   – download PDFs to temp dir, dedup by URL hash
* **ContentRouter**   – route response to HTML / PDF processor or skip
* **PolicyCrawler**   – BFS engine with depth + page limits
* **CrawlStats**      – structured logging & counters
* **ScraperUpdater**  – public API consumed by main.py / APScheduler

Deterministic ID generation
---------------------------
Each chunk ID is ``sha256(url + "|" + chunk_index)``.  Re-crawling the
same page produces the same IDs → ``upsert`` overwrites, not duplicates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse, urlunparse, parse_qs, urlencode
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, Tag

from chunking import TextChunker
from ingestion import PDFProcessor
from vector_store import VectorStore

logger = logging.getLogger(__name__)



# 

def _generate_chunk_id(url: str, chunk_index: int) -> str:
    """SHA-256 of ``url|chunk_index`` → deterministic 64-char hex ID."""
    key = f"{url}|{chunk_index}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


# 
#  1. URL NORMALIZER
# 

# Tracking query parameters to strip during normalization
_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "ref", "source", "share",
}

# URL schemes / prefixes that should never be enqueued
_SKIP_PREFIXES = ("mailto:", "javascript:", "tel:", "data:", "ftp:", "#")


def normalize_url(url: str) -> str:
    """
    Canonicalize *url* so equivalent URLs collapse to a single key.

    * Lowercases scheme + host
    * Strips fragment (#...)
    * Strips trailing /
    * Removes tracking query params (utm_*, fbclid, etc.)
    """
    parsed = urlparse(url)

    # Lowercase scheme and host
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()

    # Strip fragment
    path = parsed.path

    # Remove trailing slash (except for root "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    # Filter out tracking params
    if parsed.query:
        qs = parse_qs(parsed.query, keep_blank_values=True)
        filtered = {k: v for k, v in qs.items() if k.lower() not in _TRACKING_PARAMS}
        query = urlencode(filtered, doseq=True)
    else:
        query = ""

    return urlunparse((scheme, netloc, path, parsed.params, query, ""))


# 
#  2. ROBOTS.TXT CHECKER
# 

class RobotsChecker:
    """Cache and query robots.txt for each domain."""

    def __init__(self, user_agent: str, timeout: int = 10):
        self.user_agent = user_agent
        self.timeout = timeout
        self._cache: Dict[str, RobotFileParser] = {}

    def can_fetch(self, url: str) -> bool:
        """Return True if *url* is allowed by the domain's robots.txt."""
        parsed = urlparse(url)
        domain = f"{parsed.scheme}://{parsed.netloc}"

        if domain not in self._cache:
            rp = RobotFileParser()
            robots_url = f"{domain}/robots.txt"
            try:
                resp = requests.get(robots_url, timeout=self.timeout)
                if resp.status_code == 200:
                    rp.parse(resp.text.splitlines())
                else:
                    # No robots.txt → allow everything
                    rp.parse([])
            except Exception:
                # Network error → allow (fail-open)
                rp.parse([])
            self._cache[domain] = rp

        return self._cache[domain].can_fetch(self.user_agent, url)


# 
#  3. RATE LIMITER
# 

class RateLimiter:
    """Enforce a minimum delay between requests to the same domain."""

    def __init__(self, delay: float = 1.5):
        self.delay = delay
        self._last_request: Dict[str, float] = {}  # domain → timestamp

    def wait(self, url: str) -> None:
        """Block until enough time has passed since the last request to this domain."""
        domain = urlparse(url).netloc
        last = self._last_request.get(domain, 0.0)
        elapsed = time.time() - last
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self._last_request[domain] = time.time()


# 
#  4. RETRY HANDLER
# 

class RetryHandler:
    """Make HTTP GET requests with exponential backoff on transient errors."""

    RETRYABLE_CODES = {429, 500, 502, 503, 504}
    # 403 is NOT retryable — it means the server is actively blocking us.
    NON_RETRYABLE_CODES = {401, 403, 404, 405, 410}

    def __init__(self, max_retries: int = 3, timeout: int = 30,
                 headers: Optional[Dict[str, str]] = None):
        self.max_retries = max_retries
        self.timeout = timeout
        self.headers = headers or {}
        # Use a persistent session for cookie handling & connection reuse
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def get(self, url: str, extra_headers: Optional[Dict[str, str]] = None) -> requests.Response:
        """
        Fetch *url* with up to ``max_retries`` attempts.

        Raises ``requests.RequestException`` if all attempts fail.
        403/404 fail immediately without retrying.
        """
        merged = {**self.headers, **(extra_headers or {})}
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.get(url, headers=merged, timeout=self.timeout,
                                        allow_redirects=True)

                # Fail-fast on permanent blocks (403, 404, etc.)
                if resp.status_code in self.NON_RETRYABLE_CODES:
                    logger.warning(
                        f"[SKIP] {resp.status_code} for {url} — not retryable, skipping"
                    )
                    resp.raise_for_status()

                if resp.status_code in self.RETRYABLE_CODES and attempt < self.max_retries:
                    wait = 2 ** attempt
                    logger.warning(
                        f"[RETRY] {resp.status_code} for {url}, "
                        f"retry {attempt + 1}/{self.max_retries} in {wait}s"
                    )
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as e:
                last_exc = e
                # Don't retry if the error is a permanent block
                status = getattr(getattr(e, 'response', None), 'status_code', None)
                if status in self.NON_RETRYABLE_CODES:
                    break
                if attempt < self.max_retries:
                    wait = 2 ** attempt
                    logger.warning(
                        f"[RETRY] Error for {url}: {e}, "
                        f"retry {attempt + 1}/{self.max_retries} in {wait}s"
                    )
                    time.sleep(wait)

        raise last_exc  # type: ignore[misc]


# 
#  5. CHANGE DETECTOR  (ETag / Last-Modified)
# 

class ChangeDetector:
    """
    Persist ETag / Last-Modified per URL so unchanged pages can be skipped.

    State is stored as a JSON file (``crawl_state.json`` by default).
    """

    def __init__(self, state_file: str = "crawl_state.json"):
        self.state_file = state_file
        self._state: Dict[str, Dict[str, str]] = {}
        self._load()

    # ── persistence ──

    def _load(self) -> None:
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    self._state = json.load(f)
            except (json.JSONDecodeError, OSError):
                logger.warning(f"[CHANGE] Could not load {self.state_file}, starting fresh")
                self._state = {}

    def save(self) -> None:
        """Flush current state to disk."""
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=2)
        except OSError as e:
            logger.error(f"[CHANGE] Failed to save state: {e}")

    # ── headers ──

    def conditional_headers(self, url: str) -> Dict[str, str]:
        """Return If-None-Match / If-Modified-Since headers if we have cached values."""
        headers: Dict[str, str] = {}
        entry = self._state.get(url)
        if entry:
            if entry.get("etag"):
                headers["If-None-Match"] = entry["etag"]
            if entry.get("last_modified"):
                headers["If-Modified-Since"] = entry["last_modified"]
        return headers

    def update(self, url: str, response: requests.Response) -> None:
        """Store the ETag / Last-Modified returned by *response*."""
        self._state[url] = {
            "etag": response.headers.get("ETag", ""),
            "last_modified": response.headers.get("Last-Modified", ""),
            "last_crawled": datetime.utcnow().isoformat(),
        }

    def is_not_modified(self, response: requests.Response) -> bool:
        """True if the server returned 304 Not Modified."""
        return response.status_code == 304


# 
#  6. LINK EXTRACTOR  (scope filtering)
# 

class LinkExtractor:
    """
    Discover internal links on a page and filter them by domain whitelist.
    """

    # File extensions to skip (non-document resources)
    _SKIP_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".gif", ".svg", ".ico", ".webp",
        ".mp4", ".mp3", ".avi", ".mov", ".wmv",
        ".zip", ".tar", ".gz", ".rar", ".7z",
        ".xlsx", ".xls", ".docx", ".doc", ".pptx", ".ppt",
        ".css", ".js", ".woff", ".woff2", ".ttf", ".eot",
    }

    def __init__(self, allowed_domains: List[str],
                 path_preferences: Optional[List[str]] = None):
        # Lowercase for matching
        self.allowed_domains = [d.lower() for d in allowed_domains]
        self.path_preferences = path_preferences or []

    def extract(self, html: str, base_url: str) -> List[str]:
        """
        Return a list of normalized, in-scope URLs found in *html*.

        Links are sorted with preferred paths first.
        """
        soup = BeautifulSoup(html, "html.parser")
        links: List[str] = []

        for anchor in soup.find_all("a", href=True):
            href = anchor["href"].strip()

            # Skip non-HTTP schemes
            if any(href.lower().startswith(p) for p in _SKIP_PREFIXES):
                continue

            # Resolve relative URLs
            absolute = urljoin(base_url, href)
            normalized = normalize_url(absolute)

            # Domain check
            parsed = urlparse(normalized)
            if not self._is_allowed_domain(parsed.netloc):
                continue

            # Skip non-document resources (but keep .pdf!)
            ext = os.path.splitext(parsed.path)[1].lower()
            if ext in self._SKIP_EXTENSIONS:
                continue

            links.append(normalized)

        # Sort: preferred paths first, then alphabetical
        links = self._prioritize(links)
        return links

    def _is_allowed_domain(self, netloc: str) -> bool:
        netloc = netloc.lower()
        return any(
            netloc == d or netloc.endswith("." + d)
            for d in self.allowed_domains
        )

    def _prioritize(self, links: List[str]) -> List[str]:
        """Move links whose paths contain preferred segments to the front."""
        if not self.path_preferences:
            return links
        preferred: List[str] = []
        rest: List[str] = []
        for link in links:
            path = urlparse(link).path.lower()
            if any(seg in path for seg in self.path_preferences):
                preferred.append(link)
            else:
                rest.append(link)
        return preferred + rest


# 
#  7. HTML PROCESSOR  (enhanced content extraction)
# 

class HTMLProcessor:
    """Extract structured, readable text from an HTML page."""

    # Tags that are boilerplate (not useful policy content)
    BOILERPLATE_TAGS = {"script", "style", "nav", "footer", "header", "aside",
                        "noscript", "iframe", "form", "svg", "button",
                        "menu", "dialog", "template"}

    def extract(self, html: str, url: str) -> Tuple[str, Dict[str, str]]:
        """
        Return ``(text, metadata)`` where *text* is cleaned page content
        and *metadata* has title, description, etc.
        """
        soup = BeautifulSoup(html, "html.parser")

        # --- metadata ---
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        description = ""
        meta_desc = soup.find("meta", attrs={"name": "description"})
        if meta_desc and isinstance(meta_desc, Tag) and meta_desc.get("content"):
            description = str(meta_desc["content"]).strip()

        # --- strip boilerplate ---
        for tag in soup.find_all(self.BOILERPLATE_TAGS):
            tag.decompose()

        body = soup.body if soup.body else soup

        # --- build content sections ---
        sections: List[str] = []

        if title:
            sections.append(f"Title: {title}")
        if description:
            sections.append(f"Description: {description}")

        # Headings — output clean text without H1:/H2: tag prefixes
        for heading in body.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
            text = heading.get_text(strip=True)
            if text:
                sections.append(f"\n{text}")

        # Tables → readable text
        for table in body.find_all("table"):
            table_text = self._table_to_text(table)
            if table_text:
                sections.append(f"\n{table_text}")
            table.decompose()  # remove so it's not re-extracted below

        # Lists
        for lst in body.find_all(["ul", "ol"]):
            items = lst.find_all("li")
            for item in items:
                text = item.get_text(strip=True)
                if text:
                    sections.append(f"• {text}")

        # Remaining body text
        remaining = body.get_text(separator="\n", strip=True)
        if remaining:
            sections.append(remaining)

        # Join and clean
        full_text = "\n".join(sections)
        full_text = re.sub(r"\n{3,}", "\n\n", full_text)
        full_text = re.sub(r"[ \t]+", " ", full_text)
        full_text = full_text.strip()

        # Deduplicate consecutive identical lines
        lines = full_text.split("\n")
        deduped: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not deduped or stripped != deduped[-1].strip():
                deduped.append(line)
        full_text = "\n".join(deduped)

        metadata = {
            "source": url,
            "url": url,
            "title": title,
        }

        return full_text, metadata

    @staticmethod
    def _table_to_text(table: Tag) -> str:
        """Convert an HTML <table> to pipe-separated readable text."""
        rows: List[str] = []
        for tr in table.find_all("tr"):
            cells = [
                (td.get_text(strip=True) or "")
                for td in tr.find_all(["td", "th"])
            ]
            if any(cells):
                rows.append(" | ".join(cells))
        return "\n".join(rows)


# 
#  8. PDF DOWNLOADER
# 

class PDFDownloader:
    """Download PDF files to a temp directory, skipping already-seen URLs."""

    def __init__(self, temp_dir: str, retry_handler: RetryHandler):
        self.temp_dir = temp_dir
        self.retry_handler = retry_handler
        self._downloaded: Set[str] = set()  # normalized URLs already processed
        os.makedirs(temp_dir, exist_ok=True)

    def download(self, url: str) -> Optional[str]:
        """
        Download the PDF at *url* and return the local file path.

        Returns None if already downloaded or on failure.
        """
        normalized = normalize_url(url)
        if normalized in self._downloaded:
            logger.info(f"[PDF] Already downloaded, skipping: {url}")
            return None

        try:
            resp = self.retry_handler.get(url)

            # Generate a filename from URL hash to avoid filesystem issues
            url_hash = hashlib.md5(normalized.encode()).hexdigest()[:16]
            filename = f"{url_hash}.pdf"
            filepath = os.path.join(self.temp_dir, filename)

            with open(filepath, "wb") as f:
                f.write(resp.content)

            self._downloaded.add(normalized)
            logger.info(f"[PDF] Downloaded {url} → {filepath} ({len(resp.content)} bytes)")
            return filepath

        except Exception as e:
            logger.error(f"[PDF] Failed to download {url}: {e}")
            return None

    def cleanup_file(self, filepath: str) -> None:
        """Remove a downloaded PDF after processing."""
        try:
            if os.path.exists(filepath):
                os.unlink(filepath)
        except OSError:
            pass


# 
#  9. CONTENT ROUTER
# 

class ContentRouter:
    """Decide how to process a response based on Content-Type."""

    # MIME types we explicitly handle
    HTML_TYPES = {"text/html", "application/xhtml+xml"}
    PDF_TYPES = {"application/pdf"}

    @staticmethod
    def classify(url: str, response: requests.Response) -> str:
        """
        Return one of ``"html"``, ``"pdf"``, or ``"skip"``.
        """
        content_type = response.headers.get("Content-Type", "").lower().split(";")[0].strip()

        # Explicit Content-Type match
        if content_type in ContentRouter.HTML_TYPES:
            return "html"
        if content_type in ContentRouter.PDF_TYPES:
            return "pdf"

        # Fallback: check URL extension
        path = urlparse(url).path.lower()
        if path.endswith(".pdf"):
            return "pdf"

        # Default: treat as HTML if the response looks textual
        if content_type.startswith("text/"):
            return "html"

        return "skip"


# 
#  10. CRAWL STATS
# 

class CrawlStats:
    """Track and log crawl statistics with structured prefixes."""

    def __init__(self) -> None:
        self.pages_crawled: int = 0
        self.pdfs_processed: int = 0
        self.chunks_upserted: int = 0
        self.urls_skipped: int = 0
        self.errors: int = 0
        self.robots_blocked: int = 0
        self.not_modified: int = 0
        self.details: List[Dict[str, Any]] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pages_crawled": self.pages_crawled,
            "pdfs_processed": self.pdfs_processed,
            "chunks_upserted": self.chunks_upserted,
            "urls_skipped": self.urls_skipped,
            "errors": self.errors,
            "robots_blocked": self.robots_blocked,
            "not_modified": self.not_modified,
        }


# 
#  BFS POLICY CRAWLER
# 

class PolicyCrawler:
    """
    BFS crawler that starts from seed URLs, discovers internal links,
    routes content to the HTML or PDF processor, and upserts chunks.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        text_chunker: TextChunker,
        pdf_processor: PDFProcessor,
        *,
        allowed_domains: List[str],
        max_depth: int = 3,
        max_pages_per_domain: int = 200,
        request_delay: float = 1.5,
        max_retries: int = 3,
        request_timeout: int = 30,
        respect_robots: bool = True,
        path_preferences: Optional[List[str]] = None,
        state_file: str = "crawl_state.json",
        pdf_temp_dir: str = "tmp/policy_pdfs",
        user_agent: str = "PolicyPilotBot/1.0",
    ):
        self.vector_store = vector_store
        self.text_chunker = text_chunker
        self.pdf_processor = pdf_processor

        self.max_depth = max_depth
        self.max_pages_per_domain = max_pages_per_domain

        # Build default HTTP headers
        default_headers = {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9,hi;q=0.8",
            "Accept-Encoding": "gzip, deflate, br",
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
        }

        # Components
        self.robots = RobotsChecker(user_agent) if respect_robots else None
        self.rate_limiter = RateLimiter(delay=request_delay)
        self.retry_handler = RetryHandler(
            max_retries=max_retries, timeout=request_timeout, headers=default_headers
        )
        self.change_detector = ChangeDetector(state_file=state_file)
        self.link_extractor = LinkExtractor(
            allowed_domains=allowed_domains,
            path_preferences=path_preferences,
        )
        self.html_processor = HTMLProcessor()
        self.pdf_downloader = PDFDownloader(pdf_temp_dir, self.retry_handler)

        # Per-domain page counters
        self._domain_counts: Dict[str, int] = {}

    # ── public ──

    def crawl(self, seed_urls: List[str]) -> CrawlStats:
        """
        Run a full BFS crawl starting from *seed_urls*.

        Returns a :class:`CrawlStats` instance with totals.
        """
        stats = CrawlStats()
        visited: Set[str] = set()

        # BFS queue: (url, depth)
        queue: deque[Tuple[str, int]] = deque()
        for url in seed_urls:
            norm = normalize_url(url)
            if norm not in visited:
                queue.append((norm, 0))
                visited.add(norm)

        while queue:
            url, depth = queue.popleft()

            # --- depth guard ---
            if depth > self.max_depth:
                logger.debug(f"[SKIP] Depth {depth} exceeded for {url}")
                stats.urls_skipped += 1
                continue

            # --- per-domain page limit ---
            domain = urlparse(url).netloc
            count = self._domain_counts.get(domain, 0)
            if count >= self.max_pages_per_domain:
                logger.debug(f"[SKIP] Domain page limit reached for {domain}")
                stats.urls_skipped += 1
                continue

            # --- robots.txt ---
            if self.robots and not self.robots.can_fetch(url):
                logger.info(f"[ROBOTS] Blocked: {url}")
                stats.robots_blocked += 1
                continue

            # --- rate limit ---
            self.rate_limiter.wait(url)

            # --- fetch with conditional headers ---
            cond_headers = self.change_detector.conditional_headers(url)
            try:
                response = self.retry_handler.get(url, extra_headers=cond_headers)
            except requests.RequestException as e:
                logger.error(f"[ERROR] Failed to fetch {url}: {e}")
                stats.errors += 1
                continue

            # --- 304 Not Modified ---
            if self.change_detector.is_not_modified(response):
                logger.info(f"[SKIP] 304 Not Modified: {url}")
                stats.not_modified += 1
                continue

            # Update change-detection cache
            self.change_detector.update(url, response)

            # Bump domain counter
            self._domain_counts[domain] = count + 1

            # --- route content ---
            content_type = ContentRouter.classify(url, response)

            if content_type == "html":
                logger.info(f"[CRAWL] Processing HTML: {url} (depth={depth})")
                chunks = self._process_html(url, response.text, stats)
                stats.pages_crawled += 1
                stats.chunks_upserted += chunks

                # Discover links and enqueue
                discovered = self.link_extractor.extract(response.text, url)
                for link in discovered:
                    if link not in visited:
                        visited.add(link)
                        queue.append((link, depth + 1))

            elif content_type == "pdf":
                logger.info(f"[PDF] Processing PDF: {url}")
                chunks = self._process_pdf(url, response, stats)
                stats.pdfs_processed += 1
                stats.chunks_upserted += chunks

            else:
                logger.debug(f"[SKIP] Unsupported content-type for {url}")
                stats.urls_skipped += 1

        # Flush change-detection state
        self.change_detector.save()

        return stats

    # ── private processors ──

    def _process_html(self, url: str, html: str, stats: CrawlStats) -> int:
        """Extract text from HTML, chunk, and upsert. Returns chunk count."""
        try:
            text, metadata = self.html_processor.extract(html, url)
            if not text or len(text.strip()) < 200:
                logger.warning(f"[SKIP] Too little text from {url}")
                return 0

            raw_chunks = self.text_chunker.split_text(text, source=url)
            if not raw_chunks:
                return 0

            page_title = metadata.get("title", "")
            document_name = page_title if page_title else url

            documents = []
            for i, chunk in enumerate(raw_chunks):
                documents.append({
                    "text": chunk["text"],
                    "id": _generate_chunk_id(url, i),
                    "metadata": {
                        "source": url,
                        "url": url,
                        "title": page_title,
                        "document_name": document_name,
                        "chunk_index": i,
                        "chunk_size": len(chunk["text"]),
                    },
                })

            self.vector_store.upsert_documents(documents)
            logger.info(f"[CRAWL] Upserted {len(documents)} chunks from {url}")
            return len(documents)

        except Exception as e:
            logger.error(f"[ERROR] HTML processing failed for {url}: {e}")
            stats.errors += 1
            return 0

    def _process_pdf(self, url: str, response: requests.Response,
                     stats: CrawlStats) -> int:
        """Download PDF, extract text via PDFProcessor, chunk, and upsert."""
        filepath: Optional[str] = None
        try:
            # Write response content directly to temp file
            url_hash = hashlib.md5(normalize_url(url).encode()).hexdigest()[:16]
            os.makedirs(self.pdf_downloader.temp_dir, exist_ok=True)
            filepath = os.path.join(self.pdf_downloader.temp_dir, f"{url_hash}.pdf")

            with open(filepath, "wb") as f:
                f.write(response.content)

            logger.info(f"[PDF] Downloaded {url} → {filepath} ({len(response.content)} bytes)")

            # Use existing PDFProcessor pipeline
            text = self.pdf_processor.process_pdf(filepath)
            if not text or len(text.strip()) < 50:
                logger.warning(f"[SKIP] Too little text from PDF {url}")
                return 0

            # Extract filename from URL for metadata
            pdf_filename = os.path.basename(urlparse(url).path) or "unknown.pdf"

            raw_chunks = self.text_chunker.split_text(text, source=url)
            if not raw_chunks:
                return 0

            document_name = pdf_filename if pdf_filename and pdf_filename != "unknown.pdf" else url

            documents = []
            for i, chunk in enumerate(raw_chunks):
                documents.append({
                    "text": chunk["text"],
                    "id": _generate_chunk_id(url, i),
                    "metadata": {
                        "source": url,
                        "url": url,
                        "pdf_filename": pdf_filename,
                        "document_name": document_name,
                        "chunk_index": i,
                        "chunk_size": len(chunk["text"]),
                    },
                })

            self.vector_store.upsert_documents(documents)
            logger.info(f"[PDF] Upserted {len(documents)} chunks from {url}")
            return len(documents)

        except Exception as e:
            logger.error(f"[ERROR] PDF processing failed for {url}: {e}")
            stats.errors += 1
            return 0
        finally:
            # Clean up downloaded PDF
            if filepath and os.path.exists(filepath):
                try:
                    os.unlink(filepath)
                except OSError:
                    pass


# 
#  PUBLIC API: ScraperUpdater  (replaces v1, same interface)
# 

class ScraperUpdater:
    """
    Public API consumed by main.py and APScheduler.

    Wraps :class:`PolicyCrawler` and exposes ``run()`` / ``get_status()``.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        text_chunker: TextChunker,
        pdf_processor: Optional[PDFProcessor] = None,
        *,
        target_urls: Optional[List[str]] = None,
        allowed_domains: Optional[List[str]] = None,
        max_depth: int = 3,
        max_pages_per_domain: int = 200,
        request_delay: float = 1.5,
        max_retries: int = 3,
        request_timeout: int = 30,
        respect_robots: bool = True,
        path_preferences: Optional[List[str]] = None,
        state_file: str = "crawl_state.json",
        pdf_temp_dir: str = "tmp/policy_pdfs",
        user_agent: str = "PolicyPilotBot/1.0",
    ):
        self.target_urls = target_urls or []
        self.pdf_processor = pdf_processor or PDFProcessor()

        # Derive allowed domains from seed URLs if not specified
        if allowed_domains:
            self.allowed_domains = allowed_domains
        else:
            self.allowed_domains = list({
                urlparse(u).netloc.lower() for u in self.target_urls
            })

        self.crawler = PolicyCrawler(
            vector_store=vector_store,
            text_chunker=text_chunker,
            pdf_processor=self.pdf_processor,
            allowed_domains=self.allowed_domains,
            max_depth=max_depth,
            max_pages_per_domain=max_pages_per_domain,
            request_delay=request_delay,
            max_retries=max_retries,
            request_timeout=request_timeout,
            respect_robots=respect_robots,
            path_preferences=path_preferences,
            state_file=state_file,
            pdf_temp_dir=pdf_temp_dir,
            user_agent=user_agent,
        )

        # Bookkeeping
        self.last_run_at: Optional[datetime] = None
        self.last_run_stats: Dict[str, Any] = {}

    def run(self) -> Dict[str, Any]:
        """
        Execute one full crawl cycle for all seed URLs.

        Returns a summary dict with crawl statistics.
        """
        start = time.time()
        logger.info(
            f"=== Crawler run started — {len(self.target_urls)} seed URLs, "
            f"domains={self.allowed_domains} ==="
        )

        stats = self.crawler.crawl(self.target_urls)
        elapsed = round(time.time() - start, 2)

        results = {
            **stats.to_dict(),
            "seed_urls": self.target_urls,
            "elapsed_seconds": elapsed,
        }

        self.last_run_at = datetime.utcnow()
        self.last_run_stats = results

        logger.info(
            f"=== Crawler run finished in {elapsed}s — "
            f"{stats.pages_crawled} pages, {stats.pdfs_processed} PDFs, "
            f"{stats.chunks_upserted} chunks upserted, "
            f"{stats.errors} errors ==="
        )

        return results

    def get_status(self) -> Dict[str, Any]:
        """Return the last-run timestamp and summary statistics."""
        return {
            "last_run_at": self.last_run_at.isoformat() if self.last_run_at else None,
            "last_run_stats": self.last_run_stats,
        }


# 
#  MODULE-LEVEL CONVENIENCE RUNNER
# 

def run_scraper_job(
    vector_store: VectorStore,
    text_chunker: TextChunker,
    target_urls: List[str],
    pdf_processor: Optional[PDFProcessor] = None,
    request_timeout: int = 30,
    user_agent: Optional[str] = None,
) -> Dict[str, Any]:
    """
    One-shot helper used by both APScheduler and the standalone cron script.
    """
    updater = ScraperUpdater(
        vector_store=vector_store,
        text_chunker=text_chunker,
        pdf_processor=pdf_processor,
        target_urls=target_urls,
        request_timeout=request_timeout,
        user_agent=user_agent or "PolicyPilotBot/1.0",
    )
    return updater.run()
