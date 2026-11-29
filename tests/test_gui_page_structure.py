"""The GUI page must keep its tags balanced: an unclosed row nests every later tab inside the first one."""
from pathlib import Path

INDEX_HTML = Path(__file__).resolve().parents[1] / "whisperjav" / "webview_gui" / "assets" / "index.html"


def test_every_div_is_closed():
    text = INDEX_HTML.read_text(encoding="utf-8")
    assert text.count("<div") == text.count("</div>")
