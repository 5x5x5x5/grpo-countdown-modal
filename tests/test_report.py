"""Checks for the HTML report builder — escaping and chart basics."""

from report import bar_chart, cards, line_chart, nice_max, stat_grid, wrap_report

ROWS = [{"batch": i, "rate": i * 10.0, "noise": i * 5.0} for i in range(1, 8)]
SERIES = [
    {"key": "rate", "name": "Running avg", "cls": "s1"},
    {"key": "noise", "name": "Per batch", "cls": "dim"},
]


def test_nice_max():
    assert nice_max(73) == 100
    assert nice_max(4.2) == 5
    assert nice_max(0.03) == 0.05
    assert nice_max(0) == 1.0


def test_line_chart():
    svg = line_chart("Solve rate", ROWS, "batch", SERIES, y_max=100, suffix="%")
    assert "polyline" in svg and "legend" in svg and "Data table" in svg
    assert line_chart("empty", ROWS[:1], "batch", SERIES) == ""  # too few points
    single = line_chart("One", ROWS, "batch", SERIES[:1])
    assert "legend" not in single  # single series: no legend box


def test_bar_chart():
    svg = bar_chart("Buckets", ["a", "b"], [3, 7])
    assert svg.count('class="barg"') == 2 and "Data table" in svg


def test_untrusted_content_escaped():
    doc = wrap_report(
        "<script>alert(1)</script>",
        "sub",
        stat_grid([{"label": "x", "value": "<b>1</b>"}])
        + cards([{"title": "q<script>", "pairs": [("Base", False, "<script>bad()")]}]),
    )
    assert "<script>alert" not in doc and "<script>bad" not in doc
    assert "&lt;script&gt;" in doc
    assert doc.rstrip().endswith("</html>")
