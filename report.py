"""Static HTML training reports, replacing the Flyte lessons' live flyte.report.

Stdlib-only; the local entrypoints call this after the Modal functions return
and write a self-contained file (inline SVG + CSS + a small tooltip script).
Charts follow the house dataviz rules: thin marks, hairline grid, legend for
two or more series, hover crosshair/tooltips, and a data-table twin under
every chart so no value is gated behind hover.
"""

import html
import json


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _fmt(v: float, decimals: int, suffix: str = "") -> str:
    return f"{v:,.{decimals}f}{suffix}"


def nice_max(v: float) -> float:
    """Round up to 1/2/2.5/5 x 10^k for a clean axis top."""
    if v <= 0:
        return 1.0
    import math

    exp = math.floor(math.log10(v))
    for m in (1, 2, 2.5, 5, 10):
        top = m * 10**exp
        if v <= top:
            return top
    return 10 ** (exp + 1)


def stat_grid(stats: list[dict]) -> str:
    """Stat tiles: {"label", "value", "delta": optional str, "good": optional bool}."""
    tiles = []
    for s in stats:
        delta = ""
        if s.get("delta"):
            cls = "up" if s.get("good", True) else "down"
            delta = f'<div class="delta {cls}">{_esc(s["delta"])}</div>'
        tiles.append(
            f'<div class="stat"><div class="label">{_esc(s["label"])}</div>'
            f'<div class="value">{_esc(s["value"])}</div>{delta}</div>'
        )
    return f'<div class="statgrid">{"".join(tiles)}</div>'


# chart geometry (viewBox units)
_W, _H = 640, 260
_ML, _MR, _MT, _MB = 46, 14, 14, 34


def _table_twin(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in r) + "</tr>" for r in rows
    )
    return (
        f"<details><summary>Data table</summary><table>"
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></details>"
    )


def line_chart(
    title: str,
    rows: list[dict],
    x_key: str,
    series: list[dict],  # {"key", "name", "cls": "s1"|"dim"} — emphasized first
    y_max: float | None = None,
    decimals: int = 0,
    suffix: str = "",
    x_label: str = "",
) -> str:
    """Line chart with crosshair tooltip, endpoint label on the lead series,
    legend when there are two or more series, and a table twin."""
    if len(rows) < 2:
        return ""
    xs = [r[x_key] for r in rows]
    vals = {s["key"]: [float(r[s["key"]]) for r in rows] for s in series}
    top = y_max if y_max is not None else nice_max(max(max(v) for v in vals.values()))
    n = len(rows)
    px = [_ML + (_W - _ML - _MR) * i / (n - 1) for i in range(n)]

    def py(v: float) -> float:
        return _MT + (_H - _MT - _MB) * (1 - v / top)

    svg = []
    # hairline grid + y ticks (5 lines incl. baseline)
    for k in range(5):
        v = top * k / 4
        y = py(v)
        svg.append(
            f'<line class="grid" x1="{_ML}" y1="{y:.1f}" x2="{_W - _MR}" y2="{y:.1f}"/>'
        )
        svg.append(
            f'<text class="tick" x="{_ML - 6}" y="{y + 3.5:.1f}" text-anchor="end">'
            f"{_fmt(v, decimals, suffix)}</text>"
        )
    # x ticks: ~5, evenly spread
    for i in sorted({0, n // 4, n // 2, 3 * n // 4, n - 1}):
        svg.append(
            f'<text class="tick" x="{px[i]:.1f}" y="{_H - _MB + 16}" '
            f'text-anchor="middle">{_esc(xs[i])}</text>'
        )
    if x_label:
        svg.append(
            f'<text class="axisl" x="{(_ML + _W - _MR) / 2}" y="{_H - 2}" '
            f'text-anchor="middle">{_esc(x_label)}</text>'
        )
    # lines (draw de-emphasized series first so the lead sits on top)
    for s in reversed(series):
        pts = " ".join(f"{px[i]:.1f},{py(vals[s['key']][i]):.1f}" for i in range(n))
        svg.append(f'<polyline class="line {s["cls"]}" points="{pts}"/>')
    # end dot + direct label on the lead series only (selective labeling)
    lead = series[0]
    ex, ey = px[-1], py(vals[lead["key"]][-1])
    svg.append(f'<circle class="dot {lead["cls"]}" cx="{ex:.1f}" cy="{ey:.1f}" r="4"/>')
    svg.append(
        f'<text class="dlabel" x="{ex - 6}" y="{ey - 8}" text-anchor="end">'
        f"{_fmt(vals[lead['key']][-1], decimals, suffix)}</text>"
    )
    svg.append(
        f'<line class="xhair" x1="0" y1="{_MT}" x2="0" y2="{_H - _MB}" opacity="0"/>'
    )

    legend = ""
    if len(series) >= 2:
        legend = (
            '<div class="legend">'
            + "".join(
                f'<span class="key"><svg width="16" height="4" aria-hidden="true">'
                f'<line class="line {s["cls"]}" x1="0" y1="2" x2="16" y2="2"/></svg>'
                f"{_esc(s['name'])}</span>"
                for s in series
            )
            + "</div>"
        )

    data = _esc(
        json.dumps(
            {
                "px": [round(x, 1) for x in px],
                "labels": [str(x) for x in xs],
                "series": [
                    {
                        "name": s["name"],
                        "cls": s["cls"],
                        "vals": vals[s["key"]],
                        "dec": decimals,
                        "suf": suffix,
                    }
                    for s in series
                ],
            }
        )
    )
    table = _table_twin(
        [x_label or x_key] + [s["name"] for s in series],
        [
            [xs[i]] + [_fmt(vals[s["key"]][i], decimals, suffix) for s in series]
            for i in range(n)
        ],
    )
    return (
        f'<div class="card"><h3>{_esc(title)}</h3>{legend}'
        f'<div class="chartwrap"><svg class="linechart" viewBox="0 0 {_W} {_H}" '
        f'role="img" aria-label="{_esc(title)}" tabindex="0" data-chart="{data}">'
        f'{"".join(svg)}</svg><div class="tooltip" hidden></div></div>{table}</div>'
    )


def bar_chart(
    title: str, labels: list[str], values: list[float], suffix: str = ""
) -> str:
    """Single-series columns: ≤24px thick, rounded data-end, square baseline,
    value on the cap, per-bar hover tooltip, table twin."""
    if not values:
        return ""
    top = nice_max(max(values))
    n = len(labels)
    band = (_W - _ML - _MR) / n
    w = min(24.0, band * 0.5)
    base_y = _H - _MB

    def py(v: float) -> float:
        return _MT + (_H - _MT - _MB) * (1 - v / top)

    svg = []
    for k in range(5):
        v = top * k / 4
        y = py(v)
        svg.append(
            f'<line class="grid" x1="{_ML}" y1="{y:.1f}" x2="{_W - _MR}" y2="{y:.1f}"/>'
        )
        svg.append(
            f'<text class="tick" x="{_ML - 6}" y="{y + 3.5:.1f}" text-anchor="end">'
            f"{_fmt(v, 0, suffix)}</text>"
        )
    for i, (lab, v) in enumerate(zip(labels, values)):
        cx = _ML + band * (i + 0.5)
        x, y = cx - w / 2, py(v)
        r = min(4.0, max(0.0, base_y - y))  # rounded top, square baseline
        path = (
            f"M{x:.1f},{base_y:.1f} L{x:.1f},{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"L{x + w - r:.1f},{y:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
            f"L{x + w:.1f},{base_y:.1f} Z"
        )
        svg.append(
            f'<g class="barg"><path class="bar" d="{path}"/>'
            f'<text class="dlabel" x="{cx:.1f}" y="{y - 6:.1f}" text-anchor="middle">'
            f"{_fmt(v, 0, suffix)}</text>"
            f'<rect class="hit" x="{_ML + band * i:.1f}" y="{_MT}" width="{band:.1f}" '
            f'height="{_H - _MT - _MB}" data-label="{_esc(lab)}" '
            f'data-value="{_fmt(v, 0, suffix)}"/></g>'
        )
        svg.append(
            f'<text class="tick" x="{cx:.1f}" y="{_H - _MB + 16}" '
            f'text-anchor="middle">{_esc(lab)}</text>'
        )
    svg.append(
        f'<line class="axis" x1="{_ML}" y1="{base_y}" x2="{_W - _MR}" y2="{base_y}"/>'
    )

    table = _table_twin(
        ["", *labels], [["count", *[_fmt(v, 0, suffix) for v in values]]]
    )
    return (
        f'<div class="card"><h3>{_esc(title)}</h3>'
        f'<div class="chartwrap"><svg class="barchart" viewBox="0 0 {_W} {_H}" '
        f'role="img" aria-label="{_esc(title)}">{"".join(svg)}</svg>'
        f'<div class="tooltip" hidden></div></div>{table}</div>'
    )


def cards(items: list[dict]) -> str:
    """Example cards: {"title", "pairs": [(label, ok, text)]} — all text escaped."""
    out = []
    for item in items:
        blocks = "".join(
            f'<p class="pairhead">{_esc(label)} '
            f'<span class="badge {"pass" if ok else "fail"}">'
            f"{'&#10003; pass' if ok else '&#10007; fail'}</span></p>"
            f"<pre>{_esc(text)}</pre>"
            for label, ok, text in item["pairs"]
        )
        out.append(
            f'<div class="card example"><p><b>{_esc(item["title"])}</b></p>{blocks}</div>'
        )
    return "".join(out)


_CSS = """
:root { --page:#faf8f2; --surface:#fcfcfb; --ink:#0b0b0b; --sec:#52514e;
  --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7; --s1:#2a78d6;
  --good:#006300; --bad:#d03b3b; --border:rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) {
  :root { --page:#0d0d0d; --surface:#1a1a19; --ink:#ffffff; --sec:#c3c2b7;
    --grid:#2c2c2a; --axis:#383835; --s1:#3987e5; --good:#0ca30c;
    --bad:#e66767; --border:rgba(255,255,255,0.10); } }
body { background:var(--page); color:var(--ink); margin:0 auto; max-width:760px;
  padding:32px 20px 64px; font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
h1 { font-family:Georgia,"Times New Roman",serif; font-weight:600; font-size:30px;
  margin:0 0 4px; }
h2 { font-family:Georgia,"Times New Roman",serif; font-weight:600; font-size:20px;
  margin:24px 0 12px; }
h3 { font-size:14px; font-weight:600; margin:0 0 8px; }
.subtitle { color:var(--sec); margin:0 0 24px; }
.statgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
  gap:10px; margin:0 0 18px; }
.stat { background:var(--surface); border:1px solid var(--border); border-radius:8px;
  padding:12px 14px; }
.stat .label { color:var(--sec); font-size:12px; }
.stat .value { font-size:24px; font-weight:600; margin-top:2px; }
.delta { font-size:12px; font-weight:600; margin-top:2px; }
.delta.up { color:var(--good); } .delta.down { color:var(--bad); }
.card { background:var(--surface); border:1px solid var(--border); border-radius:8px;
  padding:16px; margin:0 0 18px; }
.chartwrap { position:relative; }
svg { width:100%; height:auto; display:block; outline:none; }
.grid { stroke:var(--grid); stroke-width:1; }
.axis { stroke:var(--axis); stroke-width:1; }
.tick { fill:var(--muted); font-size:11px; font-variant-numeric:tabular-nums; }
.axisl { fill:var(--sec); font-size:12px; }
.dlabel { fill:var(--ink); font-size:12px; font-weight:600; }
.line { fill:none; stroke-width:2; stroke-linejoin:round; stroke-linecap:round; }
.line.s1 { stroke:var(--s1); } .line.dim { stroke:var(--muted); }
.dot { stroke:var(--surface); stroke-width:2; }
.dot.s1 { fill:var(--s1); } .dot.dim { fill:var(--muted); }
.bar { fill:var(--s1); }
.barg:hover .bar { filter:brightness(1.12); }
.hit { fill:transparent; }
.xhair { stroke:var(--axis); stroke-width:1; }
.legend { display:flex; gap:16px; margin:0 0 6px; color:var(--sec); font-size:12px; }
.legend .key { display:inline-flex; align-items:center; gap:6px; }
.tooltip { position:absolute; pointer-events:none; background:var(--surface);
  border:1px solid var(--border); border-radius:6px; padding:6px 10px;
  font-size:12px; box-shadow:0 2px 8px rgba(0,0,0,0.12); min-width:110px; }
.tooltip .tx { color:var(--sec); margin-bottom:2px; }
.tooltip .row { display:flex; align-items:center; gap:6px; }
.tooltip .row .v { font-weight:600; }
.tooltip .row .nm { color:var(--sec); }
.tooltip .kl { width:12px; height:0; border-top:2px solid var(--muted); }
.tooltip .kl.s1 { border-color:var(--s1); }
details { margin-top:10px; color:var(--sec); font-size:13px; }
details summary { cursor:pointer; }
table { border-collapse:collapse; margin-top:8px; font-variant-numeric:tabular-nums; }
th, td { text-align:right; padding:3px 10px; border-bottom:1px solid var(--grid); }
th:first-child, td:first-child { text-align:left; }
.example p { margin:0 0 6px; }
.pairhead { color:var(--sec); font-size:13px; }
.badge { font-size:12px; font-weight:600; }
.badge.pass { color:var(--good); } .badge.fail { color:var(--bad); }
pre { background:var(--page); border:1px solid var(--border); border-radius:6px;
  padding:8px 10px; font-size:12.5px; overflow-x:auto; white-space:pre-wrap;
  margin:0 0 10px; }
.note { color:var(--sec); font-size:13px; }
"""

_JS = """
(function () {
  function place(tt, wrap, cx, cy) {
    var r = wrap.getBoundingClientRect();
    var x = Math.min(cx - r.left + 14, r.width - tt.offsetWidth - 4);
    var y = Math.max(cy - r.top - tt.offsetHeight - 10, 0);
    tt.style.left = Math.max(x, 0) + "px"; tt.style.top = y + "px";
  }
  function row(tt, cls, value, name) {
    var d = document.createElement("div"); d.className = "row";
    var k = document.createElement("span"); k.className = "kl " + cls;
    var v = document.createElement("span"); v.className = "v";
    v.textContent = value;                       // values lead...
    var n = document.createElement("span"); n.className = "nm";
    n.textContent = name;                        // ...labels follow (textContent: untrusted)
    d.append(k, v, n); tt.appendChild(d);
  }
  document.querySelectorAll("svg.linechart").forEach(function (svg) {
    var data = JSON.parse(svg.dataset.chart);
    var wrap = svg.parentElement, tt = wrap.querySelector(".tooltip");
    var hair = svg.querySelector(".xhair");
    function fmt(v, s) { return v.toLocaleString(undefined,
      { minimumFractionDigits: s.dec, maximumFractionDigits: s.dec }) + s.suf; }
    function show(i, cx, cy) {
      hair.setAttribute("x1", data.px[i]); hair.setAttribute("x2", data.px[i]);
      hair.setAttribute("opacity", "1");
      tt.textContent = "";
      var h = document.createElement("div"); h.className = "tx";
      h.textContent = data.labels[i]; tt.appendChild(h);
      data.series.forEach(function (s) { row(tt, s.cls, fmt(s.vals[i], s), s.name); });
      tt.hidden = false; place(tt, wrap, cx, cy);
    }
    function hide() { tt.hidden = true; hair.setAttribute("opacity", "0"); }
    var idx = data.px.length - 1;
    svg.addEventListener("pointermove", function (e) {
      var r = svg.getBoundingClientRect(), vx = (e.clientX - r.left) * 640 / r.width;
      var best = 0;
      data.px.forEach(function (p, i) {
        if (Math.abs(p - vx) < Math.abs(data.px[best] - vx)) best = i; });
      idx = best; show(idx, e.clientX, e.clientY);
    });
    svg.addEventListener("pointerleave", hide);
    svg.addEventListener("focus", function () {
      var r = svg.getBoundingClientRect();
      show(idx, r.left + data.px[idx] * r.width / 640, r.top + 40);
    });
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", function (e) {  // same details on keyboard
      if (e.key === "ArrowLeft") idx = Math.max(0, idx - 1);
      else if (e.key === "ArrowRight") idx = Math.min(data.px.length - 1, idx + 1);
      else return;
      e.preventDefault();
      var r = svg.getBoundingClientRect();
      show(idx, r.left + data.px[idx] * r.width / 640, r.top + 40);
    });
  });
  document.querySelectorAll("svg.barchart .hit").forEach(function (hit) {
    var wrap = hit.closest(".chartwrap"), tt = wrap.querySelector(".tooltip");
    hit.addEventListener("pointermove", function (e) {
      tt.textContent = "";
      row(tt, "s1", hit.dataset.value, hit.dataset.label);
      tt.hidden = false; place(tt, wrap, e.clientX, e.clientY);
    });
    hit.addEventListener("pointerleave", function () { tt.hidden = true; });
  });
})();
"""


def wrap_report(title: str, subtitle: str, body: str) -> str:
    return (
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{_esc(title)}</title><style>{_CSS}</style></head>"
        f"<body><h1>{_esc(title)}</h1><p class='subtitle'>{_esc(subtitle)}</p>"
        f"{body}<script>{_JS}</script></body></html>"
    )


def write_report(path: str, html_doc: str) -> str:
    with open(path, "w") as f:
        f.write(html_doc)
    return path
