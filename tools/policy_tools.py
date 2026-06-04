"""
Helpers for checking and fetching policy PDFs from comparefirst.sg.

check_policy_exists   — returns True if a PDF/MD with a matching stem exists
                        under raw_policies/.
download_policy_pdf   — downloads the product-summary PDF to
                        raw_policies/crawled/<insurer>/ and converts to
                        Markdown for the RAG retriever.
"""

import logging
import re
from pathlib import Path

import requests
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent
_POLICIES_DIR = _PROJECT_ROOT / "raw_policies" / "crawled"


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _find_existing_pdf(policy_name: str) -> Path | None:
    target = _normalise(policy_name)
    root = _PROJECT_ROOT / "raw_policies"
    if not root.exists():
        return None
    for pdf in root.rglob("*.pdf"):
        if _normalise(pdf.stem) == target:
            return pdf
    return None


def _find_existing_md(policy_name: str) -> Path | None:
    target = _normalise(policy_name)
    root = _PROJECT_ROOT / "raw_policies"
    if not root.exists():
        return None
    for md in root.rglob("*.md"):
        if _normalise(md.stem) == target:
            return md
    return None


@tool
def check_policy_exists(policy_name: str) -> bool:
    """
    Check whether a policy document (PDF or Markdown) already exists locally.

    Args:
        policy_name: Policy name as returned by the crawler.

    Returns:
        True if a matching document is already present.
    """
    found = _find_existing_pdf(policy_name) is not None or _find_existing_md(policy_name) is not None
    logger.info("[policy_tools] check_policy_exists(%r) → %s", policy_name, found)
    return found


@tool
def download_policy_pdf(policy_name: str, product_summary_url: str, insurer: str = "unknown") -> str:
    """
    Download a policy's Product Summary PDF and convert it to Markdown.

    Steps:
      1. Skip download if the document already exists.
      2. Download the PDF from product_summary_url to raw_policies/crawled/<insurer>/.
      3. Convert the PDF to Markdown for the RAG retriever.

    Args:
        policy_name:         Human-readable policy name used as the filename stem.
        product_summary_url: Direct URL to the PDF.
        insurer:             Sub-folder name under raw_policies/crawled/.

    Returns:
        A one-line status string describing what happened.
    """
    existing = _find_existing_pdf(policy_name)
    if existing:
        return f"Already exists: {existing.relative_to(_PROJECT_ROOT)}"

    safe_name = re.sub(r"[^\w\- ]", "_", policy_name).strip()
    dest_dir = _POLICIES_DIR / insurer
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{safe_name}.pdf"

    logger.info("[policy_tools] Downloading %s → %s", product_summary_url, dest_path)
    try:
        resp = requests.get(product_summary_url, timeout=60, stream=True)
        resp.raise_for_status()
        with dest_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                fh.write(chunk)
    except Exception as exc:
        logger.error("[policy_tools] Download failed: %s", exc)
        return f"Download failed: {exc}"

    logger.info("[policy_tools] Saved %s (%.1f KB)", dest_path.name, dest_path.stat().st_size / 1024)

    try:
        from tools.policyCrawler.convert_to_md import convert_pdf_to_md
        convert_pdf_to_md(dest_path)
        return f"Downloaded and converted {dest_path.name} to Markdown."
    except Exception as md_exc:
        logger.warning("[policy_tools] MD conversion failed for %s: %s", dest_path.name, md_exc)
        return f"Downloaded {dest_path.name} (MD conversion failed: {md_exc})."


def load_policy_document(policy_name: str) -> str:
    """Load the full Markdown text of a policy, or empty string if not found."""
    md = _find_existing_md(policy_name)
    if md:
        try:
            return md.read_text(encoding="utf-8")
        except Exception as exc:
            logger.warning("[policy_tools] Could not read %s: %s", md, exc)
    return ""
