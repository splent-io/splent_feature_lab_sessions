"""What the chat can do besides talking: search the web, read a page and
read a document's text. The browser asks the portal, and puts what comes
back in front of the model with the question.

The search goes to a SearXNG next to the portal (LAB_SESSIONS_SEARCH_URL).
Pages are fetched by the portal itself, so nothing on its own networks may
be asked for: every address a name resolves to, and every redirect, has to
be a public one.
"""

import codecs
import html
import io
import ipaddress
import re
import socket
import zipfile
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

import requests
from flask_babel import lazy_gettext as _l

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0"
MAX_PAGE_BYTES = 3 * 1024 * 1024
MAX_REDIRECTS = 4
PAGE_TIMEOUT = (4, 8)
SEARCH_TIMEOUT = 10
MAX_TEXT = 200_000


class ToolError(Exception):
    """Something the person can read: why a page or a file gave no text."""


# ---------------------------------------------------------------- addresses


def _public(address):
    ip = ipaddress.ip_address(address)
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def check_url(url):
    """``url`` if it is http(s) on a public address; ToolError otherwise."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ToolError(_l("only http and https links"))
    if parts.username or parts.password:
        raise ToolError(_l("links with credentials are not followed"))
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or None)
    except (socket.gaierror, UnicodeError):
        raise ToolError(_l("that address does not exist")) from None
    if not infos or not all(_public(info[4][0]) for info in infos):
        raise ToolError(_l("that address is not on the internet"))
    return url


# ---------------------------------------------------------------- HTML


class _Text(HTMLParser):
    """The readable text of a page: no scripts, menus, cookie notices or
    footers, and only the <main> or <article> when the page has one."""

    SKIP = {
        "script",
        "style",
        "noscript",
        "svg",
        "template",
        "nav",
        "footer",
        "aside",
        "form",
        "button",
        "select",
        "iframe",
        "dialog",
    }
    BLOCK = {
        "p",
        "div",
        "section",
        "article",
        "main",
        "br",
        "li",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "pre",
        "blockquote",
        "table",
        "ul",
        "ol",
        "dd",
        "dt",
        "header",
        "figcaption",
    }
    VOID = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "source",
        "track",
        "wbr",
    }
    ROLES = {
        "navigation",
        "menu",
        "menubar",
        "search",
        "banner",
        "contentinfo",
        "dialog",
        "complementary",
    }
    # Words in a class or an id that mark what is around the content.
    NOISE = {
        "nav",
        "navbar",
        "navigation",
        "menu",
        "dropdown",
        "sidebar",
        "breadcrumb",
        "breadcrumbs",
        "cookie",
        "cookies",
        "consent",
        "banner",
        "footer",
        "toc",
        "share",
        "social",
        "popup",
        "modal",
        "skip",
        "advert",
        "ads",
        "newsletter",
        "editsection",
        "reference",
    }
    FRAME = {"html", "body", "main", "article"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.main, self.title = [], [], ""
        self._stack, self._in_title = [], False

    def _noise(self, tag, attrs):
        if tag in self.SKIP or "hidden" in attrs:
            return True
        if attrs.get("aria-hidden") == "true" or attrs.get("role") in self.ROLES:
            return True
        if tag in self.FRAME:
            return False
        words = re.split(
            r"[\s_-]+", f"{attrs.get('class') or ''} {attrs.get('id') or ''}"
        )
        return any(word.lower() in self.NOISE for word in words)

    def _skipping(self):
        return bool(self._stack) and self._stack[-1][1]

    def _in_main(self):
        return bool(self._stack) and self._stack[-1][2]

    def _add(self, text):
        if self._skipping():
            return
        self.parts.append(text)
        if self._in_main():
            self.main.append(text)

    def handle_starttag(self, tag, attrs):
        attrs = {name: value or "" for name, value in attrs}
        if tag == "title":
            self._in_title = True
            return
        if tag in self.VOID:
            if tag == "br":
                self._add("\n")
            return
        skip = self._skipping() or self._noise(tag, attrs)
        main = (
            self._in_main() or tag in ("main", "article") or attrs.get("role") == "main"
        )
        self._stack.append((tag, skip, main))
        if tag in self.BLOCK:
            self._add("\n")
        if tag == "li":
            self._add("- ")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
            return
        for depth in range(len(self._stack) - 1, -1, -1):
            if self._stack[depth][0] == tag:
                if tag in self.BLOCK:
                    self._add("\n")
                del self._stack[depth:]
                return

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        else:
            self._add(data)


def html_text(markup):
    """(title, readable text) of an HTML page."""
    parser = _Text()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:  # noqa: BLE001 - broken markup still gave some text
        pass
    main = tidy("".join(parser.main))
    text = main if len(main) >= 300 else tidy("".join(parser.parts))
    return " ".join(parser.title.split()), text


def tidy(text):
    lines = (" ".join(line.split()) for line in text.splitlines())
    text = "\n".join(line for line in lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ---------------------------------------------------------------- documents


def pdf_text(data):
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ToolError(_l("PDF files cannot be read here")) from None
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        pages = []
        size = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
            size += len(text)
            if size > MAX_TEXT:
                break
    except Exception:  # noqa: BLE001 - whatever pypdf raises
        raise ToolError(_l("the PDF could not be read")) from None
    text = tidy("\n\n".join(pages))
    if not text:
        raise ToolError(_l("the PDF has no text (scanned pages?)"))
    return text


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


def _office(data):
    try:
        return zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ToolError(_l("the file is damaged")) from None


def _xml(book, name):
    info = book.getinfo(name)
    if info.file_size > 50 * 1024 * 1024:
        raise ToolError(_l("the file is too large"))
    return ElementTree.fromstring(book.read(name))


def docx_text(data):
    book = _office(data)
    try:
        body = _xml(book, "word/document.xml")
    except KeyError:
        raise ToolError(_l("it is not a Word document")) from None
    out = []
    for paragraph in body.iter(W + "p"):
        out.append(
            "".join(
                node.text or ("\t" if node.tag == W + "tab" else "")
                for node in paragraph.iter()
                if node.tag in (W + "t", W + "tab")
            )
        )
    return tidy("\n".join(out))


def pptx_text(data):
    book = _office(data)
    slides = sorted(
        (n for n in book.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
        key=lambda n: int(re.search(r"(\d+)", n.rsplit("/", 1)[1]).group(1)),
    )
    if not slides:
        raise ToolError(_l("it is not a PowerPoint presentation"))
    out = []
    for number, name in enumerate(slides, 1):
        root = _xml(book, name)
        lines = [
            "".join(t.text or "" for t in p.iter(A + "t")) for p in root.iter(A + "p")
        ]
        out.append(f"--- {number} ---\n" + "\n".join(line for line in lines if line))
    return tidy("\n\n".join(out))


READERS = {"pdf": pdf_text, "docx": docx_text, "pptx": pptx_text}


def file_text(name, data):
    """The text of an uploaded document, by its extension."""
    kind = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    reader = READERS.get(kind)
    if reader is None:
        raise ToolError(_l("that kind of file cannot be read"))
    text = reader(data)
    if not text:
        raise ToolError(_l("the file has no text"))
    return text[:MAX_TEXT]


# ---------------------------------------------------------------- pages


def _codec(name):
    try:
        return codecs.lookup(name.strip(" \"'")).name
    except (LookupError, AttributeError):
        return None


def decode(data, content_type, html=False):
    """Text of a response: the charset its header or its <meta> names,
    else UTF-8 when it is valid UTF-8, else Windows-1252."""
    named = re.search(r"charset=([\w.:-]+)", content_type or "", re.I)
    if not named and html:
        named = re.search(rb"<meta[^>]+charset=[\"']?([\w.:-]+)", data[:4096], re.I)
    codec = named and _codec(
        named.group(1).decode("ascii", "ignore")
        if isinstance(named.group(1), bytes)
        else named.group(1)
    )
    if codec:
        return data.decode(codec, "replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def fetch(url, limit=MAX_TEXT):
    """{url, title, text} of a public web page, a PDF or a plain text file."""
    session = requests.Session()
    session.trust_env = False
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "es,en;q=0.8"}
    try:
        for _ in range(MAX_REDIRECTS + 1):
            check_url(url)
            response = session.get(
                url,
                headers=headers,
                timeout=PAGE_TIMEOUT,
                stream=True,
                allow_redirects=False,
            )
            if response.is_redirect:
                url = urljoin(url, response.headers.get("Location", ""))
                response.close()
                continue
            break
        else:
            raise ToolError(_l("too many redirects"))
        if response.status_code >= 400:
            raise ToolError(
                _l("the page answered %(status)s", status=response.status_code)
            )
        data = b""
        for chunk in response.iter_content(64 * 1024):
            data += chunk
            if len(data) > MAX_PAGE_BYTES:
                break
        response.close()
    except requests.RequestException:
        raise ToolError(_l("the page did not answer")) from None
    kind = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    host = urlsplit(url).hostname or url
    if kind == "application/pdf" or data[:5] == b"%PDF-":
        return {"url": url, "title": host, "text": pdf_text(data)[:limit]}
    if kind.startswith("text/") and "html" not in kind or kind.endswith("json"):
        text = decode(data, response.headers.get("Content-Type"))
        return {"url": url, "title": host, "text": tidy(text)[:limit]}
    if "html" not in kind and "xml" not in kind:
        raise ToolError(_l("that link is not a page or a document"))
    markup = decode(data, response.headers.get("Content-Type"), html=True)
    title, text = html_text(markup)
    if not text:
        raise ToolError(_l("the page has no text (it may need JavaScript)"))
    return {"url": url, "title": title or host, "text": text[:limit]}


# ---------------------------------------------------------------- search


def search(base, query, language="", count=5, read=3, excerpt=3000):
    """The web's top ``count`` results for ``query`` through SearXNG, the
    first ``read`` of them with an excerpt of their page."""
    try:
        response = requests.get(
            base.rstrip("/") + "/search",
            params={"q": query, "format": "json", "language": language or "all"},
            headers={"User-Agent": USER_AGENT},
            timeout=SEARCH_TIMEOUT,
        )
        response.raise_for_status()
        found = response.json().get("results") or []
    except (requests.RequestException, ValueError):
        raise ToolError(_l("the search did not answer")) from None
    results, seen = [], set()
    for item in found:
        url = item.get("url") or ""
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        results.append(
            {
                "url": url,
                "title": tidy(html.unescape(item.get("title") or "")) or url,
                "snippet": tidy(html.unescape(item.get("content") or ""))[:500],
                "text": "",
            }
        )
        if len(results) == count:
            break

    def read_one(result):
        try:
            result["text"] = fetch(result["url"], excerpt)["text"]
        except ToolError:
            pass

    if read and results:
        with ThreadPoolExecutor(max_workers=read) as pool:
            list(pool.map(read_one, results[:read]))
    return results
