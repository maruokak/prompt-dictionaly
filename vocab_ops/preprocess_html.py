import sys
import argparse
import re
import urllib.request
from pathlib import Path
from bs4 import BeautifulSoup, Tag

DROP_SELECTORS = [
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "header",
    "nav",
    "footer",
    "aside.prompt-usage",
    ".swell-block-postLink",
    ".p-toc",
]

PROMPT_ATTRS = (
    "data-copy",
    "data-prompt",
    "data-clipboard-text",
    "data-tag",
    "data-value",
)

UI_NOISE_TEXTS = {"＋ 追加", "+ 追加", "追加", "コピー", "copy"}


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_url(source: str) -> bool:
    return source.lower().startswith(("http://", "https://"))


def fetch_html_from_url(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
        content_type = resp.headers.get("Content-Type", "")

    charset_match = re.search(r"charset=([^\s;]+)", content_type, re.IGNORECASE)
    if charset_match:
        encoding = charset_match.group(1).strip("\"'")
    else:
        meta_match = re.search(
            rb'<meta[^>]+charset=["\']?\s*([A-Za-z0-9_-]+)',
            raw_bytes[:4096],
            re.IGNORECASE,
        )
        encoding = meta_match.group(1).decode("ascii", errors="ignore") if meta_match else "utf-8"

    try:
        return raw_bytes.decode(encoding, errors="replace")
    except LookupError:
        return raw_bytes.decode("utf-8", errors="replace")


def load_raw_html(source: str, timeout: int = 30, save_html: Path | None = None) -> str:
    if is_url(source):
        raw_html = fetch_html_from_url(source, timeout=timeout)
        if save_html is not None:
            save_html.parent.mkdir(parents=True, exist_ok=True)
            save_html.write_text(raw_html, encoding="utf-8")
        return raw_html

    html_path = Path(source)
    return html_path.read_text(encoding="utf-8", errors="replace")


def is_prompt_header(label: str) -> bool:
    low = label.lower()
    return "プロンプト" in label or "prompt" in low or "タグ" in label or "tag" in low


def extract_cell_prompt_value(td: Tag) -> str:
    for attr in PROMPT_ATTRS:
        if td.has_attr(attr) and norm_text(str(td[attr])):
            return norm_text(str(td[attr]))
        el = td.select_one(f"[{attr}]")
        if el and el.get(attr):
            val = norm_text(str(el[attr]))
            if val:
                return val

    for sel in ("input[type='text']", "input:not([type])", "textarea", "code", "pre"):
        el = td.select_one(sel)
        if el:
            if el.name == "input" and el.get("value"):
                val = norm_text(str(el["value"]))
                if val:
                    return val
            val = norm_text(el.get_text(" ", strip=True))
            if val and val not in UI_NOISE_TEXTS:
                return val

    return ""


def extract_cell_text(td: Tag) -> str:
    td_clone = BeautifulSoup(str(td), "html.parser")

    for el in td_clone.select("button, input[type='button'], input[type='submit']"):
        txt = norm_text(el.get_text(" ", strip=True))
        if not txt or txt in UI_NOISE_TEXTS or "追加" in txt or "コピー" in txt:
            el.decompose()

    for el in td_clone.select(".add-btn, .copy-btn"):
        el.decompose()

    text = norm_text(td_clone.get_text(" ", strip=True))
    if text in UI_NOISE_TEXTS:
        return ""
    return text


def extract_table_rows(table: Tag, keep_raw_on_empty: bool = False) -> list[str]:
    lines: list[str] = []
    headers = [norm_text(th.get_text(" ", strip=True)) for th in table.select("thead th")]

    rows_el = table.select("tbody tr") or table.find_all("tr")
    for tr in rows_el:
        cells = tr.find_all(["td", "th"], recursive=False)
        if not cells:
            continue
        if all(c.name == "th" for c in cells):
            continue

        parts: list[str] = []
        prompt_empty = False

        for idx, td in enumerate(cells):
            label = headers[idx] if idx < len(headers) and headers[idx] else f"col{idx + 1}"
            cell_text = extract_cell_text(td)
            attr_val = extract_cell_prompt_value(td)

            if is_prompt_header(label):
                value = cell_text or attr_val
                if not value:
                    prompt_empty = True
                parts.append(f"{label}: {value}")
            else:
                if attr_val and attr_val not in cell_text:
                    parts.append(f"{label}: {cell_text} (copy: {attr_val})")
                else:
                    parts.append(f"{label}: {cell_text}")

        row_line = " | ".join(p for p in parts if p)
        if row_line:
            lines.append(f"- {row_line}")
            if prompt_empty and keep_raw_on_empty:
                raw_tr = norm_text(str(tr))
                lines.append(f"  [RAW_TR] {raw_tr[:400]}")
    return lines


def html_to_extraction_text(
    source: str,
    out_path: Path,
    keep_raw_on_empty: bool = False,
    timeout: int = 30,
    save_html: Path | None = None,
) -> None:
    raw_html = load_raw_html(source, timeout=timeout, save_html=save_html)
    soup = BeautifulSoup(raw_html, "html.parser")

    for sel in DROP_SELECTORS:
        for el in soup.select(sel):
            el.decompose()

    container = soup.select_one("main .post_content") or soup.select_one("main") or soup.body or soup

    headings: list[tuple[int, str, str]] = []
    blocks: list[str] = []

    if is_url(source):
        blocks.append(f"[SOURCE url={source}]")

    def current_path() -> str:
        return " > ".join(title for _, _, title in headings) if headings else "ROOT"

    def current_section_id() -> str:
        return headings[-1][1] if headings else "body#0"

    for el in container.find_all(["h2", "h3", "table", "p", "div"], recursive=True):
        if el.find_parent(["table", ".swell-block-balloon"]):
            continue

        if el.name in ("h2", "h3"):
            level = 2 if el.name == "h2" else 3
            title = norm_text(el.get_text(" ", strip=True))
            if not title:
                continue
            sec_id = el.get("id") or ""
            if not sec_id:
                anchor = el.find(id=True)
                sec_id = str(anchor["id"]) if anchor else f"h{level}_{len(blocks)}"

            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, str(sec_id), title))
            blocks.append(f"\n[SECTION id={current_section_id()} path={current_path()}]")

        elif el.name == "table":
            rows = extract_table_rows(el, keep_raw_on_empty=keep_raw_on_empty)
            if rows:
                blocks.append("\n".join(rows))

        elif el.name == "div" and "swell-block-balloon" in (el.get("class") or []):
            msg = el.select_one(".swell-balloon-text") or el
            text = norm_text(msg.get_text(" ", strip=True))
            if text:
                blocks.append(f"[BALLOON] {text}")

        elif el.name == "p" and not el.find_parent("table"):
            text = norm_text(el.get_text(" ", strip=True))
            if text and text not in UI_NOISE_TEXTS:
                blocks.append(text)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(blocks).strip() + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args_list = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Convert HTML file or URL to extraction text.")
    parser.add_argument("source", help="Input HTML file path or http(s) URL.")
    parser.add_argument("output_txt", type=Path)
    parser.add_argument("--keep-raw-on-empty", action="store_true", help="Keep raw <tr> when prompt is empty.")
    parser.add_argument("--timeout", type=int, default=30, help="HTTP request timeout in seconds.")
    parser.add_argument("--save-html", type=Path, default=None, help="Optionally save downloaded HTML.")
    if not args_list:
            parser.print_help()
            return
    
    args = parser.parse_args(args_list)
    html_to_extraction_text(
        args.source,
        args.output_txt,
        keep_raw_on_empty=args.keep_raw_on_empty,
        timeout=args.timeout,
        save_html=args.save_html,
    )


if __name__ == "__main__":
    main()
