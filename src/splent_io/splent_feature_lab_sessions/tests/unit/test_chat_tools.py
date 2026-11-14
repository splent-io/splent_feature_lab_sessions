"""What the chat reads for the model: only public pages, the text of a
page, of a Word document and of a presentation."""

import io
import zipfile

import pytest

from splent_io.splent_feature_lab_sessions import chat_tools
from splent_io.splent_feature_lab_sessions.chat_tools import ToolError


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost:5000/",
        "http://10.200.0.11:8000/v1/models",
        "http://192.168.100.27/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:10.0.0.1]/",
        "http://0.0.0.0/",
        "file:///etc/passwd",
        "ftp://example.com/",
        "http://user:secret@example.com/",
        "http://",
    ],
)
def test_only_public_addresses_are_fetched(url):
    with pytest.raises(ToolError):
        chat_tools.check_url(url)


def test_a_name_that_resolves_inside_is_refused(monkeypatch):
    monkeypatch.setattr(
        chat_tools.socket,
        "getaddrinfo",
        lambda *a, **k: [
            (2, 1, 6, "", ("93.184.215.14", 0)),
            (2, 1, 6, "", ("10.0.0.5", 0)),
        ],
    )
    with pytest.raises(ToolError):
        chat_tools.check_url("https://looks-public.example/")


def test_a_public_name_is_fetched(monkeypatch):
    monkeypatch.setattr(
        chat_tools.socket,
        "getaddrinfo",
        lambda *a, **k: [(2, 1, 6, "", ("93.184.215.14", 0))],
    )
    assert chat_tools.check_url("https://example.com/a") == "https://example.com/a"


def test_a_page_gives_its_title_and_its_text():
    title, text = chat_tools.html_text(
        "<html><head><title> The  page </title><style>p{}</style></head>"
        "<body><nav>Menu</nav><h1>Heading</h1><p>First &amp; second.</p>"
        "<script>var x = 1;</script><ul><li>one</li><li>two</li></ul>"
        "<footer>Legal</footer></body></html>"
    )
    assert title == "The page"
    assert text == "Heading\n\nFirst & second.\n\n- one\n\n- two"


def _zip(files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as book:
        for name, body in files.items():
            book.writestr(name, body)
    return data.getvalue()


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'


def test_a_word_document_gives_its_paragraphs():
    docx = _zip(
        {
            "word/document.xml": f"<w:document {W}><w:body>"
            "<w:p><w:r><w:t>Hello</w:t></w:r><w:r><w:t xml:space='preserve'> world</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>a</w:t><w:tab/><w:t>b</w:t></w:r></w:p>"
            "</w:body></w:document>"
        }
    )
    assert chat_tools.file_text("notes.DOCX", docx) == "Hello world\na b"


def test_a_presentation_gives_its_slides_in_order():
    def slide(text):
        return f"<p:sld {A} xmlns:p='p'><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:sld>"

    pptx = _zip(
        {
            "ppt/slides/slide10.xml": slide("Ten"),
            "ppt/slides/slide2.xml": slide("Two"),
            "ppt/slides/slide1.xml": slide("One"),
        }
    )
    text = chat_tools.file_text("talk.pptx", pptx)
    assert text.index("One") < text.index("Two") < text.index("Ten")
    assert text.startswith("--- 1 ---\nOne")


@pytest.mark.parametrize(
    "name, data",
    [
        ("a.docx", b"not a zip"),
        ("a.docx", _zip({"other.xml": "<x/>"})),
        ("a.pptx", _zip({"word/document.xml": "<x/>"})),
        ("a.exe", b"MZ"),
        ("noextension", b"x"),
    ],
)
def test_files_that_give_no_text_say_why(name, data):
    with pytest.raises(ToolError) as error:
        chat_tools.file_text(name, data)
    assert str(error.value)


def test_the_search_keeps_web_results_once_and_reads_the_first(monkeypatch):
    class Answer:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "results": [
                    {
                        "url": "https://a.example/",
                        "title": "A &amp; B",
                        "content": "about a",
                    },
                    {"url": "https://a.example/", "title": "again"},
                    {"url": "magnet:?xt=1", "title": "torrent"},
                    {"url": "https://b.example/", "title": "", "content": ""},
                ]
            }

    asked = {}

    def get(url, params, **kwargs):
        asked.update(url=url, params=params)
        return Answer()

    def fetch(url, limit):
        if url == "https://b.example/":
            raise ToolError("no")
        return {"url": url, "title": "x", "text": "page of " + url}

    monkeypatch.setattr(chat_tools.requests, "get", get)
    monkeypatch.setattr(chat_tools, "fetch", fetch)
    results = chat_tools.search("http://searxng:8080/", "spark", "es")
    assert asked["url"] == "http://searxng:8080/search"
    assert asked["params"] == {"q": "spark", "format": "json", "language": "es"}
    assert results == [
        {
            "url": "https://a.example/",
            "title": "A & B",
            "snippet": "about a",
            "text": "page of https://a.example/",
        },
        {
            "url": "https://b.example/",
            "title": "https://b.example/",
            "snippet": "",
            "text": "",
        },
    ]


def test_pages_are_read_in_the_charset_they_say_or_in_utf8():
    text = "Señal ¶ café"
    assert chat_tools.decode(text.encode(), "text/html") == text
    assert chat_tools.decode(text.encode(), "text/html", html=True) == text
    assert (
        chat_tools.decode(text.encode("latin-1"), "text/plain; charset=ISO-8859-1")
        == text
    )
    meta = b'<meta charset="iso-8859-1">' + text.encode("latin-1")
    assert chat_tools.decode(meta, "text/html", html=True).endswith(text)
    assert chat_tools.decode(text.encode("cp1252"), "text/plain") == text
    assert chat_tools.decode(text.encode(), "text/html; charset=nonsense") == text
