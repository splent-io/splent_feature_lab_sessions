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

    def fetch(url, limit=chat_tools.MAX_TEXT):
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


def _answer(results):
    class Answer:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": results}

    return lambda url, params, **kwargs: Answer()


def test_the_search_reads_every_result_and_gives_what_bears_on_the_question(
    monkeypatch,
):
    # The answer sits far down a long page: the model has to get it, not
    # only the page's opening.
    long_page = "\n".join(
        ["Spark lab. An introduction to the machines."]
        + [f"Unrelated paragraph number {n} about something else." for n in range(400)]
        + ["The DGX Spark has 128 GB of unified memory."]
        + [f"More filler {n}." for n in range(400)]
    )
    pages = {f"https://{n}.example/": long_page for n in range(5)}
    monkeypatch.setattr(
        chat_tools.requests,
        "get",
        _answer([{"url": url, "title": url} for url in pages]),
    )
    monkeypatch.setattr(
        chat_tools,
        "fetch",
        lambda url, limit=chat_tools.MAX_TEXT: {
            "url": url,
            "title": "",
            "text": pages[url],
        },
    )
    results = chat_tools.search("http://searxng:8080", "memoria unified memory DGX")
    assert len(results) == 5
    for result in results:
        assert result["text"].startswith("Spark lab.")
        assert "The DGX Spark has 128 GB of unified memory." in result["text"]
        assert "…" in result["text"]
        assert len(result["text"]) <= 5000 + 200


def test_the_search_does_not_wait_for_a_slow_page(monkeypatch):
    import threading

    let_go = threading.Event()

    def fetch(url, limit=chat_tools.MAX_TEXT):
        if url == "https://slow.example/":
            let_go.wait(5)
        return {"url": url, "title": "", "text": "page of " + url}

    monkeypatch.setattr(
        chat_tools.requests,
        "get",
        _answer(
            [
                {"url": "https://slow.example/", "title": "slow", "content": "s"},
                {"url": "https://fast.example/", "title": "fast", "content": "f"},
            ]
        ),
    )
    monkeypatch.setattr(chat_tools, "fetch", fetch)
    monkeypatch.setattr(chat_tools, "READ_DEADLINE", 0.5)
    try:
        results = chat_tools.search("http://searxng:8080", "q")
    finally:
        let_go.set()
    assert [r["text"] for r in results] == ["", "page of https://fast.example/"]
    assert results[0]["snippet"] == "s"


def test_a_short_page_is_given_whole_and_a_long_one_by_its_opening_without_a_match():
    assert chat_tools.passages("short text", "anything", 100) == "short text"
    text = "\n".join(f"line {n} of the page" for n in range(500))
    out = chat_tools.passages(text, "zzzz", 300)
    assert out.startswith("line 0 of the page\nline 1 of the page")
    assert "…" not in out
    assert len(out) <= 300


def test_words_meet_across_accents_and_endings():
    out = chat_tools.passages(
        "Inicio.\n" + "relleno sin nada\n" * 300 + "Los procesadores gráficos.\n",
        "procesador grafico",
        200,
    )
    assert "Los procesadores gráficos." in out


@pytest.mark.parametrize(
    "link, page",
    [
        (
            "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fes.wikipedia.org%2Fwiki%2FSpark&rut=x",
            "https://es.wikipedia.org/wiki/Spark",
        ),
        (
            "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fb%3Fc%3D1%26d%3D2",
            "https://a.example/b?c=1&d=2",
        ),
        (
            "https://www.google.com/url?q=https://a.example/x&sa=U",
            "https://a.example/x",
        ),
        ("https://www.google.co.uk/url?url=https://a.example/y", "https://a.example/y"),
        (
            "https://www.bing.com/ck/a?!&&p=abc&u=a1aHR0cHM6Ly9hLmV4YW1wbGUvcGFnZT9xPTE&ntb=1",
            "https://a.example/page?q=1",
        ),
        (
            "https://r.search.yahoo.com/_ylt=A/RV=2/RE=1/RO=10/RU=https%3a%2f%2fa.example%2fz/RK=2/RS=x-",
            "https://a.example/z",
        ),
        ("//a.example/path", "https://a.example/path"),
        (
            "https://a.example/wiki/Mercury_(planet)",
            "https://a.example/wiki/Mercury_(planet)",
        ),
        (
            "https://duckduckgo.com/l/?uddg=javascript%3Aalert(1)",
            "https://duckduckgo.com/l/?uddg=javascript%3Aalert(1)",
        ),
    ],
)
def test_search_engine_redirections_lead_to_the_page(link, page):
    assert chat_tools.real_url(link) == page


def test_the_search_gives_the_pages_not_the_engines_redirections(monkeypatch):
    monkeypatch.setattr(
        chat_tools.requests,
        "get",
        _answer(
            [
                {
                    "url": "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F",
                    "title": "a",
                },
                {"url": "https://a.example/", "title": "a again"},
            ]
        ),
    )
    results = chat_tools.search("http://searxng:8080", "q", read=0)
    assert [r["url"] for r in results] == ["https://a.example/"]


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
