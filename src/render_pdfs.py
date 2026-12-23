"""Render report/cfo_memo.html and report/final_report.html to crisp vector PDFs via Playwright."""

from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright

REPORT_DIR = Path(__file__).resolve().parent.parent / "report"


def render_pdf(html_path: Path, pdf_path: Path) -> int:
    url = html_path.resolve().as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="load")
        page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            prefer_css_page_size=True,
        )
        browser.close()
    # Count PDF pages cleanly via /Type /Page regex (zero external libs!)
    raw = pdf_path.read_bytes()
    import re
    pages = len(re.findall(rb"/Type\s*/Page(?!s)", raw))
    return pages


def main() -> None:
    memo_pages = render_pdf(REPORT_DIR / "cfo_memo.html", REPORT_DIR / "cfo_memo.pdf")
    rep_pages = render_pdf(REPORT_DIR / "final_report.html", REPORT_DIR / "final_report.pdf")
    print(f"cfo_memo.pdf: {(REPORT_DIR / 'cfo_memo.pdf').stat().st_size:,} bytes | pages={memo_pages}")
    print(f"final_report.pdf: {(REPORT_DIR / 'final_report.pdf').stat().st_size:,} bytes | pages={rep_pages}")


if __name__ == "__main__":
    main()
