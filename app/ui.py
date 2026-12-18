"""Visual building blocks for the Streamlit app: tokens, CSS and HTML parts.

Kept apart from the app logic so the look can be checked and changed in one place.
"""

from __future__ import annotations

from html import escape

# Design tokens. Galvanised-steel greys for the shop floor, one green for
# "release", one red for "hold", and hazard-tape yellow used only for the
# decision cut-off, so the eye always finds the line between the two.
STEEL = "#E6EAED"     # page
PLATE = "#F6F7F8"     # raised surfaces
INK = "#16222E"       # text
GRAPHITE = "#55626E"  # secondary text
RULE = "#C5CDD4"      # hairlines
RELEASE = "#1F6F54"   # fast-track
HOLD = "#A3271F"      # full QA
TAPE = "#F2B705"      # the cut-off

FONT_URL = ("https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@"
            "62..125,400..800&display=swap")

CSS = f"""
<style>
@import url('{FONT_URL}');
:root {{
  --steel:{STEEL}; --plate:{PLATE}; --ink:{INK}; --graphite:{GRAPHITE};
  --rule:{RULE}; --release:{RELEASE}; --hold:{HOLD}; --tape:{TAPE};
}}
.dr, .dr * {{ font-family: 'Archivo', system-ui, sans-serif; color: var(--ink); }}
.dr p {{ max-width: 72ch; line-height: 1.5; margin: 0 0 .6rem; }}
.dr .muted {{ color: var(--graphite); }}
.dr .num {{ font-variant-numeric: tabular-nums; }}

/* Masthead */
.dr-mast {{ display:flex; align-items:flex-end; justify-content:space-between; gap:2rem;
  flex-wrap:wrap; padding: .25rem 0 1.1rem; border-bottom: 2px solid var(--ink); margin-bottom: .4rem; }}
.dr-mast h1 {{ font-size: 2.35rem; font-weight: 800; font-stretch: 118%; letter-spacing: -.01em;
  line-height: 1; margin: 0; padding: 0; }}
.dr-mast .lede {{ margin:.55rem 0 0; color: var(--graphite); max-width: 60ch; }}
.dr-mast .stats {{ display:flex; gap: 1.8rem; margin:0; }}
.dr-mast .stats div {{ min-width: 7.5rem; }}
.dr-mast .stats b {{ display:block; font-size:1.25rem; font-weight:700; font-variant-numeric: tabular-nums; }}
.dr-mast .stats span {{ font-size:.8rem; color: var(--graphite); line-height:1.25; display:block; }}

/* The inspection tag: the one loud element on the page */
.dr-tag {{ position:relative; padding: 1.35rem 1.5rem 1.2rem 3.4rem; border-radius: 4px 18px 18px 4px;
  color:#fff; clip-path: polygon(0 18px, 18px 0, 100% 0, 100% 100%, 18px 100%, 0 calc(100% - 18px)); }}
.dr-tag.release {{ background: var(--release); }}
.dr-tag.hold {{ background: var(--hold); }}
.dr-tag::before {{ content:""; position:absolute; left:1.15rem; top:50%; width:14px; height:14px;
  margin-top:-7px; border-radius:50%; background: var(--steel); box-shadow: inset 0 0 0 3px rgba(0,0,0,.18); }}
.dr-tag * {{ color:#fff; }}
.dr-tag .verdict {{ font-size: 2.6rem; font-weight: 800; font-stretch: 125%; line-height: 1;
  letter-spacing:-.01em; margin:0; }}
.dr-tag .why {{ margin:.55rem 0 0; font-size:1rem; opacity:.92; max-width: 46ch; }}

/* Risk scale with the cut-off drawn as hazard tape */
.dr-scale {{ margin: 1.3rem 0 .4rem; }}
.dr-scale .track {{ position:relative; height: 14px; border-radius: 7px; display:flex; }}
.dr-scale .track .lo {{ background: var(--release); border-radius: 7px 0 0 7px; }}
.dr-scale .track .hi {{ background: var(--hold); border-radius: 0 7px 7px 0; flex:1; }}
.dr-scale .cut {{ position:absolute; top:-7px; bottom:-7px; width: 8px; margin-left:-4px;
  background: repeating-linear-gradient(135deg, var(--tape) 0 4px, var(--ink) 4px 8px); border-radius:2px; }}
.dr-scale .pin {{ position:absolute; top:-9px; width: 4px; margin-left:-2px; height: 32px;
  background: var(--ink); border-radius:2px; }}
.dr-scale .pin span {{ position:absolute; top:34px; left:50%; transform: translateX(-50%); white-space:nowrap;
  font-weight:700; font-size:.95rem; font-variant-numeric: tabular-nums; }}
.dr-scale .ends {{ display:flex; justify-content:space-between; font-size:.8rem; color: var(--graphite);
  margin-top: 2.1rem; }}

/* Reasons */
.dr-reasons {{ width:100%; border-collapse: collapse; margin-top:.3rem; }}
.dr-reasons td {{ padding: .5rem .4rem; border-bottom: 1px solid var(--rule); vertical-align: middle; }}
.dr-reasons td.sig {{ width: 34%; }}
.dr-reasons td.sig b {{ display:block; font-weight:600; }}
.dr-reasons td.sig small {{ color: var(--graphite); font-size:.82rem; font-variant-numeric: tabular-nums; }}
.dr-reasons .bar {{ position:relative; height: 10px; background: transparent; }}
.dr-reasons .bar::before {{ content:""; position:absolute; left:50%; top:-6px; bottom:-6px; width:1px; background: var(--graphite); }}
.dr-reasons .bar i {{ position:absolute; top:0; height:10px; border-radius:2px; }}
.dr-reasons .bar i.up {{ left:50%; background: var(--hold); }}
.dr-reasons .bar i.down {{ right:50%; background: var(--release); }}
.dr-reasons td.dir {{ width: 18%; font-size:.88rem; white-space: nowrap; }}

/* Section headings and fact rows used across tabs */
.dr h2 {{ font-size: 1.45rem; font-weight: 700; font-stretch: 112%; margin: 1.4rem 0 .5rem; padding:0; }}
.dr h3 {{ font-size: 1.05rem; font-weight: 700; margin: 1.1rem 0 .35rem; padding:0; }}
.dr-facts {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 0;
  border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); margin: .6rem 0 1rem; }}
.dr-facts div {{ padding: .7rem .9rem .7rem 0; }}
.dr-facts div + div {{ border-left: 1px solid var(--rule); padding-left: .9rem; }}
.dr-facts b {{ display:block; font-size: 1.5rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
.dr-facts span {{ font-size: .85rem; color: var(--graphite); }}
.dr-table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; margin:.4rem 0 1rem; }}
.dr-table th {{ text-align:left; font-weight:600; font-size:.85rem; color: var(--graphite);
  border-bottom: 2px solid var(--ink); padding:.4rem .6rem .4rem 0; }}
.dr-table td {{ border-bottom: 1px solid var(--rule); padding:.45rem .6rem .45rem 0; }}
.dr-table tr.pick td {{ font-weight:700; }}
.dr-steps {{ padding-left: 1.2rem; margin:.3rem 0 1rem; }}
.dr-steps li {{ margin: .25rem 0; max-width: 72ch; line-height:1.45; }}
.dr-note {{ border-left: 4px solid var(--tape); padding: .5rem .9rem; background: var(--plate); margin: .6rem 0 1rem; }}

/* Streamlit chrome, kept quiet */
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
[data-testid="stTabs"] button p {{ font-size: 1rem; font-weight: 600; }}
@media (max-width: 640px) {{
  .dr-mast h1 {{ font-size: 1.8rem; }}
  .dr-tag .verdict {{ font-size: 2rem; }}
  .dr-mast .stats {{ gap: 1rem; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f}%"


def masthead(missed: float, fast_track: float, saving: float) -> str:
    return f"""
<div class="dr dr-mast">
  <div>
    <h1>Batch release check</h1>
    <p class="lede">Scores a finished manufacturing batch and says whether it can skip full
    quality inspection or must go through it, and which signals drove that call.</p>
  </div>
  <div class="stats">
    <div><b>{pct(missed, 2)}</b><span>of high-defect batches missed</span></div>
    <div><b>{pct(fast_track)}</b><span>of good batches fast-tracked</span></div>
    <div><b>{pct(saving)}</b><span>less inspection cost than checking everything</span></div>
  </div>
</div>
<p class="dr muted" style="font-size:.82rem;margin:.2rem 0 0">Figures are from 648 test batches the
model never saw during training, at the default cost setting.</p>
"""


def tag(p: float, threshold: float) -> str:
    hold = p >= threshold
    verdict = "Send to full QA" if hold else "Fast-track release"
    why = (f"Its risk of being a high-defect batch is {pct(p)}, at or above the {pct(threshold)} cut-off."
           if hold else
           f"Its risk of being a high-defect batch is {pct(p, 1)}, below the {pct(threshold)} cut-off.")
    return f"""<div class="dr dr-tag {'hold' if hold else 'release'}" role="status">
  <p class="verdict">{verdict}</p><p class="why">{why}</p></div>"""


def scale(p: float, threshold: float, calibration_line: str) -> str:
    t, q = f"{threshold * 100:.2f}%", f"{p * 100:.2f}%"
    # Keep the pin's label inside the track near either end.
    edge = ("left:auto;right:0;transform:none" if p > 0.92 else
            "left:0;transform:none" if p < 0.08 else "")
    return f"""<div class="dr dr-scale">
  <div class="track" aria-hidden="true"><div class="lo" style="width:{t}"></div><div class="hi"></div>
    <div class="cut" style="left:{t}"></div>
    <div class="pin" style="left:{q}"><span style="{edge}">{pct(p, 1)}</span></div></div>
  <div class="ends"><span>Fast-track below {pct(threshold)}</span><span>Full QA at {pct(threshold)} and above</span></div>
</div>
<p class="dr muted" style="font-size:.9rem">{escape(calibration_line)}</p>"""


def reasons(rows: list[dict], typical: dict, integers: set[str] = frozenset()) -> str:
    peak = max((abs(r["contribution"]) for r in rows), default=1) or 1
    body = []
    for r in rows:
        width = abs(r["contribution"]) / peak * 50
        up = r["contribution"] > 0
        v, t = r["value"], typical.get(r["feature"])
        whole = r["feature"] in integers or abs(v) >= 100
        fmt = (lambda x: f"{x:,.0f}") if whole else (lambda x: f"{x:,.2f}")
        typ = f", typical {fmt(t)}" if t is not None else ""
        body.append(f"""<tr><td class="sig"><b>{escape(r['label'])}</b><small>{fmt(v)}{typ}</small></td>
<td><div class="bar"><i class="{'up' if up else 'down'}" style="width:{width:.1f}%"></i></div></td>
<td class="dir">{'Raises risk' if up else 'Lowers risk'}</td></tr>""")
    return f'<table class="dr dr-reasons">{"".join(body)}</table>'


def facts(items: list[tuple[str, str]]) -> str:
    cells = "".join(f"<div><b>{escape(v)}</b><span>{escape(k)}</span></div>" for k, v in items)
    return f'<div class="dr dr-facts">{cells}</div>'


def table(headers: list[str], rows: list[list[str]], pick: int | None = None) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        f"<tr{' class=pick' if i == pick else ''}>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>"
        for i, row in enumerate(rows)
    )
    return f'<table class="dr dr-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
