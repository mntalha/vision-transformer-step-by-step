"""Pictures and step-by-step pages for TinyViT, rendered as self-contained HTML.

Three pages: one forward pass through a trained Vision Transformer (`steps_html`), training (`training_html`) and
inference (`inference_html`). No JavaScript: every step is a hidden radio button. The Back/Next buttons and the boxes
in the drawings are <label>s that check one of them, and CSS shows the matching step. The output renders the same in
VS Code and Jupyter notebooks and in a saved .html file. `python vit_explorer.py` trains the model and writes all
three pages.
"""

from __future__ import annotations

import copy
import html
import re
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np

from tiny_vit import (
    CLASSES, DET_CLASSES, FIRST_PATCH, GRID, IMAGE_SIZE, N_DET, N_PATCHES, NO_OBJECT, PATCH_PIXELS, PATCH_SIZE,
    SEG_CLASSES, TOKENS, Example, ForwardTrace, HeadTrace, TinyViT, backward, box_iou, datasets, evaluate, loss,
    match, predict, train,
)

HEAD_COLORS = ("#bc4c00", "#bf3989", "#1a7f37", "#0969da")
SMALL = (30, 19)
HIDDEN_FILL = "#e1e4e8"
FOCUS = "#e3a008"
_WHITE = np.array([255.0, 255.0, 255.0])
_RED = np.array([178.0, 24.0, 43.0])
_BLUE = np.array([33.0, 102.0, 172.0])
_DARK_BLUE = np.array([8.0, 48.0, 107.0])
_INK = np.array([31.0, 35.0, 40.0])
_MONO = "ui-monospace,Consolas,monospace"
_SANS = "Segoe UI,Helvetica,Arial,sans-serif"

esc = html.escape

CSS = """<style>
.tx{font:13px/1.5 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif;color:#1f2328;background:#fff;
 border:1px solid #d0d7de;border-radius:10px;padding:12px 16px;max-width:1240px;box-sizing:border-box;overflow-x:auto}
.tx *{box-sizing:border-box}
.tx h2{font-size:18px;margin:0 0 2px;color:#1f2328;border:0;padding:0}
.tx h3{font-size:16px;margin:6px 0 2px;color:#1f2328;border:0;padding:0}
.tx h4{font-size:13.5px;margin:14px 0 4px;color:#1f2328}
.tx p,.tx ul,.tx ol{margin:4px 0 8px;max-width:900px}
.tx li{margin:2px 0}
.tx .lead{color:#57606a;margin:0 0 6px}
.tx code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;background:#f6f8fa;
 border-radius:4px;padding:0 4px;color:#1f2328}
.tx .note{background:#fff8c5;border:1px solid #d4a72c;border-radius:6px;padding:6px 10px;margin:8px 0;max-width:900px}
.tx .py{color:#57606a;font-size:12px;margin:8px 0 0}
.tx .hint{color:#57606a;font-size:12px}
.tx .iot{font-family:ui-monospace,Consolas,monospace;font-size:12px;background:#ddf4ff;color:#0550ae;
 border-radius:6px;padding:1px 7px}
.tx .flow{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px;margin:8px 0}
.tx .group{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:flex-start;border:1px solid #d0d7de;border-radius:8px;
 padding:4px 8px 6px}
.tx figure.m{margin:0;display:flex;flex-direction:column;align-items:flex-start}
.tx figure.m .mt{font-weight:600;font-size:12px;margin-bottom:2px}
.tx figure.m .ms{font-size:11px;color:#57606a;margin-top:1px;max-width:360px}
.tx figure.m .ms b{font-family:ui-monospace,Consolas,monospace;color:#0550ae;font-weight:600;margin-right:3px}
.tx figure.m svg{display:block;max-width:100%;height:auto}
.tx .op{display:flex;flex-direction:column;align-items:center;min-width:30px;max-width:110px;text-align:center}
.tx .op b{font-size:20px;color:#57606a;line-height:1.1;font-weight:400}
.tx .op b.w{font-size:12.5px;font-weight:600;color:#1f2328;line-height:1.25}
.tx .op span{font-size:11px;color:#57606a;line-height:1.2}
.tx .chips{display:flex;flex-wrap:wrap;gap:4px;align-items:center;margin:4px 0}
.tx .chip{font-family:ui-monospace,Consolas,monospace;font-size:12px;border:1px solid #d0d7de;border-radius:6px;
 padding:1px 7px;background:#f6f8fa;white-space:nowrap}
.tx .chip small{color:#57606a;font-size:10px;margin-right:5px}
.tx .chip.on{background:#fff1e5;border-color:#fb8f44;font-weight:600}
.tx .bars{display:grid;grid-template-columns:max-content 220px max-content;gap:3px 10px;align-items:center;
 font-size:12px;margin:6px 0}
.tx .bars .bar{height:11px;background:#eaeef2;border-radius:3px;overflow:hidden}
.tx .bars .bar i{display:block;height:100%;background:#8c959f}
.tx .bars .on{font-weight:700}
.tx .bars .bar.on i{background:#1a7f37}
.tx .compare{display:flex;flex-wrap:wrap;gap:8px 36px}
.tx table.t{border-collapse:collapse;font-size:12px;margin:6px 0}
.tx table.t tr,.tx table.mix tr{background:transparent}
.tx table.t th{background:#f6f8fa;text-align:left;font-weight:600}
.tx table.t th,.tx table.t td{border:1px solid #d8dee4;padding:3px 8px;vertical-align:middle;text-align:left}
.tx table.mix{border-collapse:collapse;margin:6px 0}
.tx table.mix td{padding:2px 6px;vertical-align:middle;font-size:12px;border:0;text-align:left}
.tx table.mix td.r{text-align:right;font-family:ui-monospace,Consolas,monospace;font-weight:600}
.tx table.mix tr.dim{opacity:.5}
.tx table.mix tr.sum td{border-top:2px solid #1f2328;padding-top:5px}
.tx .calc{font-family:ui-monospace,Consolas,monospace;font-size:12px;background:#f6f8fa;border:1px solid #d8dee4;
 border-radius:6px;padding:6px 10px;margin:6px 0;line-height:1.7;max-width:980px;overflow-x:auto;white-space:nowrap}
.tx .calc .hint{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
.tx .par{display:flex;flex-direction:column;align-items:center;gap:4px;margin:8px 0;max-width:900px}
.tx .par .lanes{display:flex;gap:18px;align-items:flex-start;justify-content:center;flex-wrap:wrap}
.tx .par .lane{border:1px solid var(--hc);border-top-width:5px;border-radius:8px;padding:4px 10px 8px;
 display:flex;flex-direction:column;align-items:center;gap:2px;background:#fff}
.tx .par .lt{font-weight:700;color:var(--hc)}
.tx .par .arrow{color:#57606a;font-size:12px;text-align:center}
.tx .legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:11.5px;color:#57606a;margin:4px 0 8px;align-items:center}
.tx .sw{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin-right:4px;
 border:1px solid #d0d7de}
.tx .stepper>input{display:none}
.tx .prog{display:flex;flex-wrap:wrap;align-items:flex-end;gap:4px 12px;margin:6px 0 2px}
.tx .pg{display:flex;flex-direction:column;gap:1px}
.tx .pg small{font-size:10px;color:#57606a;padding-left:2px}
.tx .pg>span{display:flex;gap:2px}
.tx label.ps{min-width:21px;height:21px;border-radius:11px;border:1px solid #d0d7de;background:#fff;color:#57606a;
 font-size:10.5px;line-height:19px;text-align:center;cursor:pointer;padding:0 5px}
.tx label.ps:hover{box-shadow:0 0 0 2px #54aeff}
.tx .arch{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start;margin:8px 0 4px}
.tx .az{width:196px;border:1px solid #d0d7de;border-radius:10px;padding:6px 7px 8px;background:#fafbfc}
.tx .az.wide{width:244px}
.tx .az h5{margin:0;font-size:12.5px;display:flex;align-items:center;gap:6px;color:#1f2328}
.tx .az .sub{font-size:10.5px;color:#57606a;margin:1px 0 5px;line-height:1.25}
.tx i.zl{font-style:normal;display:inline-block;min-width:17px;height:17px;border-radius:4px;background:#1f2328;
 color:#fff;font-size:10.5px;font-weight:700;text-align:center;line-height:17px}
.tx label.ab{display:flex;justify-content:space-between;align-items:center;gap:4px;border:1px solid #d0d7de;
 border-radius:6px;padding:2px 6px;font-size:11px;background:#fff;cursor:pointer;line-height:1.3;color:#1f2328;
 min-height:22px}
.tx label.ab:hover{box-shadow:0 0 0 2px #54aeff}
.tx label.ab .ak{font-size:9.5px;color:#8c959f;white-space:nowrap}
.tx label.ab i.zl{min-width:14px;height:14px;line-height:14px;font-size:9.5px;margin-left:4px}
.tx label.ab.blk{border:2px dashed #8250df}
.tx label.ab.mini{justify-content:center;padding:2px 0;font-weight:700}
.tx .dn{text-align:center;color:#8c959f;font-size:10px;line-height:13px;height:13px;white-space:nowrap}
.tx .pill{text-align:center;font-size:10.5px;color:#57606a;line-height:1.25}
.tx .bgrid{display:grid;grid-template-columns:minmax(0,1fr) 18px}
.tx .bgrid>*{grid-column:1}
.tx .bgrid>.rail{grid-column:2;border:2px solid #afb8c1;border-left:0;border-radius:0 8px 8px 0;position:relative}
.tx .bgrid>.rail::after{content:"";position:absolute;left:-8px;bottom:-6px;border:5px solid transparent;
 border-right-color:#afb8c1}
.tx .lanes3{display:flex;gap:6px}
.tx .hl{flex:1;min-width:0;border:1px solid var(--hc);border-top-width:4px;border-radius:7px;padding:2px 4px 4px;
 background:#fff}
.tx .hl .hlt{font-size:10.5px;font-weight:700;color:var(--hc);text-align:center}
.tx .hgrid{display:grid;grid-template-columns:1fr 1fr 22px;column-gap:3px}
.tx .hgrid>.span2{grid-column:1 / 3}
.tx .hgrid>.span3{grid-column:1 / 4}
.tx .hgrid>.vr{grid-column:3;justify-self:center;width:2px;background:#afb8c1;position:relative;margin-bottom:5px}
.tx .hgrid>.vr::after{content:"";position:absolute;left:-4px;bottom:-9px;border:5px solid transparent;
 border-top-color:#afb8c1}
.tx .where{font-size:12px;color:#57606a;margin:0 0 4px}
.tx .where b{color:#0969da}
.tx .fbar{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px;color:#57606a;margin:6px 0 8px}
.tx .fbar label{border:1px solid #d0d7de;border-radius:6px;padding:0 8px;cursor:pointer;background:#fff;
 font-family:ui-monospace,Consolas,monospace;color:#1f2328}
.tx .fbar label:hover{box-shadow:0 0 0 2px #54aeff}
.tx .steps>.step{display:none;border:1px solid #d0d7de;border-radius:10px;padding:8px 14px 10px;background:#fff;
 box-shadow:0 1px 4px rgba(31,35,40,.12)}
.tx .nav{display:flex;align-items:center;gap:10px;margin:2px 0 4px}
.tx .nav .at{color:#57606a;font-size:12px;flex:1;text-align:center}
.tx .btn{border:1px solid #d0d7de;border-radius:6px;padding:3px 12px;cursor:pointer;background:#f6f8fa;
 font-weight:600;font-size:12.5px;user-select:none;white-space:nowrap}
.tx .btn:hover{background:#eaeef2}
.tx .btn.next{background:#1f883d;border-color:#1a7f37;color:#fff}
.tx .btn.next:hover{background:#1a7f37}
.tx .btn.off{opacity:.35;cursor:default}
.tx .chg{font-size:12px;color:#57606a;margin:0 0 6px}
.tx svg .fr{display:none}
.tx .fx{display:none}
.tx .lanes2{display:flex;flex-direction:column;gap:6px}
.tx .lane2{border:1px solid var(--hc);border-left-width:5px;border-radius:8px;padding:2px 8px 4px;background:#fff}
.tx .lane2>.lt{font-weight:700;color:var(--hc);font-size:12px}
.tx .lane2 .flow,.tx .lane2 .group{margin:2px 0}
@keyframes txIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.tx .step .flow>*{animation:txIn .45s ease both}
.tx .step .flow>*:nth-child(2){animation-delay:.25s}
.tx .step .flow>*:nth-child(3){animation-delay:.5s}
.tx .step .flow>*:nth-child(4){animation-delay:.75s}
.tx .step .flow>*:nth-child(5){animation-delay:1s}
.tx .step .flow>*:nth-child(n+6){animation-delay:1.25s}
@media (prefers-reduced-motion:reduce){.tx .step *{animation:none!important}}
.tx a{color:#0969da}
.tx .gap{height:4px}
.tx .lp{border:2px dashed #8250df;border-radius:10px;background:#fbf8ff;padding:3px 5px 5px;margin:1px 0}
.tx .lp>.lpt{font-size:10.5px;font-weight:700;color:#8250df;text-align:center;margin-bottom:3px;line-height:1.25}
.tx .az.kvz{width:min-content;min-width:196px}
.tx .kvg{display:grid;gap:3px;align-items:center}
.tx .kvg .kh{font-size:9.5px;color:#57606a;text-align:center;line-height:1.15;white-space:nowrap;overflow:hidden;
 font-family:ui-monospace,Consolas,monospace}
.tx .kvg .kl{font-size:10.5px;color:#57606a;white-space:nowrap;padding-right:3px}
.tx .kvg .kb{grid-column:1 / -1;border-top:1px dashed #d0d7de}
.tx label.kc{height:24px;border:1.5px dashed #c4ccd4;border-radius:5px;background:#fff;color:#afb8c1;font-size:9.5px;
 display:flex;align-items:center;justify-content:center;cursor:pointer;font-family:ui-monospace,Consolas,monospace}
.tx label.kc:hover{box-shadow:0 0 0 2px #54aeff}
.tx .dgrid{display:grid;grid-template-columns:1fr 1fr 1fr;column-gap:3px}
.tx .dgrid>.vr{justify-self:center;width:2px;background:#afb8c1;position:relative;margin-bottom:5px}
.tx .dgrid>.vr::after{content:"";position:absolute;left:-4px;bottom:-9px;border:5px solid transparent;
 border-top-color:#afb8c1}
.tx .tgrid{display:grid;grid-template-columns:minmax(0,1fr) 22px}
.tx .tgrid>*{grid-column:1}
.tx .tgrid>.brail{grid-column:2;justify-self:center;width:3px;background:#fb8f44;position:relative;margin:12px 0 4px}
.tx .tgrid>.brail::before{content:"";position:absolute;left:-5px;top:-9px;border:6px solid transparent;
 border-bottom-color:#fb8f44}
.tx .pb{display:inline-block;width:64px;height:9px;background:#eaeef2;border-radius:3px;overflow:hidden;
 vertical-align:middle;margin-right:5px}
.tx .pb i{display:block;height:100%;background:#1a7f37}
.tx svg.chart{display:block;max-width:100%;height:auto;margin:6px 0}
.tx .fbar .pkg{display:inline-grid;grid-template-columns:repeat(4,auto);gap:2px;vertical-align:middle}
.tx .fbar label.pk{padding:1px 2px 0;display:flex;flex-direction:column;align-items:center;line-height:1.1;
 font-size:9px}
.tx .fbar label.pk svg{display:block}
.tx .gal{display:flex;flex-wrap:wrap;gap:10px 16px;margin:6px 0}
.tx .gal figure{margin:0;display:flex;flex-direction:column;align-items:center;font-size:11px;color:#57606a;
 text-align:center;max-width:190px;line-height:1.35}
.tx .gal figure b{color:#1f2328}
.tx .az.heads{width:292px}
.tx .lanes3.tight{gap:4px}
.tx .lanes3.tight .hl{padding:2px 3px 4px}
.tx .lanes3.tight .hlt{font-size:10px;line-height:1.2;margin-bottom:2px}
.tx .lanes3.tight .pill{font-size:9.5px}
.tx .nomask{border:1.5px dashed #afb8c1;border-radius:6px;color:#8c959f;font-size:10px;text-align:center;
 padding:1px 4px;line-height:1.3}
.tx .nomask s{color:#57606a}
.tx .tag{display:inline-block;border-radius:4px;padding:0 5px;color:#fff;font-size:11px;font-weight:600;
 line-height:16px}
</style>"""


# Small text helpers


def _shape(shape: Sequence[int]) -> str:
    dims = [str(int(s)) for s in shape]
    return "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")"


def _num(value: float, digits: int = 2) -> str:
    text = f"{value:.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text.replace("-", "−")


def _cell_text(value: float, kind: str) -> str:
    if np.isneginf(value):
        return "−∞"
    if kind == "pixel":
        return f"{value:.0f}" if value in (0, 1) else _num(value)
    return f"{value:.0%}" if kind == "prob" else _num(value)


def _p(text: str, cls: str = "") -> str:
    return f'<p class="{cls}">{text}</p>' if cls else f"<p>{text}</p>"


def _note(text: str) -> str:
    return f'<div class="note">{text}</div>'


def _py(code: str) -> str:
    return f'<p class="py">In Python: <code>{esc(code)}</code></p>'


def _head_color(h: int) -> str:
    return HEAD_COLORS[h % len(HEAD_COLORS)]


def _quote(word: str) -> str:
    return f"“{esc(word)}”"


# Pictures of tables of numbers


def _fill(value: float, kind: str, scale: float) -> tuple[str, bool]:
    """Cell color and whether its text should be white."""
    if kind in ("prob", "pixel"):
        t = float(np.clip(value, 0.0, 1.0))
        rgb = _WHITE + ((_DARK_BLUE if kind == "prob" else _INK) - _WHITE) * t
        light_text = t > 0.5
    else:
        t = float(np.clip(value / scale, -1.0, 1.0))
        rgb = _WHITE + ((_RED if t > 0 else _BLUE) - _WHITE) * abs(t)
        light_text = abs(t) > 0.6
    r, g, b = (int(round(c)) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}", light_text


def matrix_svg(
    values: np.ndarray,
    rows: Sequence[str] | None = None,
    cols: Sequence[str] | None = None,
    *,
    kind: str = "signed",
    scale: float | None = None,
    hidden: np.ndarray | None = None,
    highlight_rows: Iterable[int] = (),
    col_groups: Sequence[tuple[int, int, str, str]] = (),
    border: str | None = None,
    focus: bool = False,
    focus_from: int = 0,
    new_rows: Iterable[int] = (),
    cells: Iterable[tuple[int, int]] = (),
    cell: tuple[int, int] = (34, 20),
) -> str:
    """Draw a table of numbers: red = positive, blue = negative; kind="prob" shades 0-100% in blue, kind="pixel"
    shades 0-1 from white to black.

    -inf entries and `hidden` cells are gray. With `focus`, every row gets an outline that the step-by-step page
    shows only for the row being followed; row i is token number focus_from + i. `new_rows` and `cells` get a green
    outline.
    """
    a = np.atleast_2d(np.asarray(values, dtype=float))
    n, m = a.shape
    hide = ~np.isfinite(a)
    if hidden is not None:
        hide = hide | np.atleast_2d(np.asarray(hidden, dtype=bool))
    if scale is None:
        visible = np.abs(a[~hide])
        scale = float(visible.max()) if visible.size and visible.max() > 0 else 1.0
    cw, ch = cell
    pad = 4
    left = int(10 + 6.3 * max(len(str(r)) for r in rows)) if rows else pad
    top = (17 if cols is not None else pad) + (15 if col_groups else 0)
    width, height = left + m * cw + pad, top + n * ch + pad
    font = min(9.5, cw / 3.4)
    rects, numbers, labels = [], [], []
    for i in range(n):
        for j in range(m):
            x, y = left + j * cw, top + i * ch
            fill, light_text = (HIDDEN_FILL, False) if hide[i, j] else _fill(a[i, j], kind, scale)
            rects.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" fill="{fill}"/>')
            color = ' fill="#fff"' if light_text else (' fill="#8c959f"' if hide[i, j] else "")
            numbers.append(
                f'<text x="{x + cw / 2:g}" y="{y + ch / 2 + font * 0.36:.1f}"{color}>{_cell_text(a[i, j], kind)}</text>'
            )
    for i, label in enumerate(rows or []):
        labels.append(
            f'<text x="{left - 6}" y="{top + i * ch + ch / 2 + 4:.1f}" text-anchor="end">{esc(str(label))}</text>'
        )
    for j, label in enumerate(cols or []):
        labels.append(
            f'<text x="{left + j * cw + cw / 2:g}" y="{top - 5}" text-anchor="middle" font-size="10" '
            f'fill="#57606a">{esc(str(label))}</text>'
        )
    marks = []
    for i in highlight_rows:
        marks.append(
            f'<rect x="{left - 1.5}" y="{top + int(i) * ch - 1.5}" width="{m * cw + 3}" height="{ch + 3}" '
            'fill="none" stroke="#1f2328" stroke-width="2.5" rx="3"/>'
        )
    for i in new_rows:
        marks.append(
            f'<rect x="{left - 1.5}" y="{top + int(i) * ch - 1.5}" width="{m * cw + 3}" height="{ch + 3}" '
            'fill="none" stroke="#1a7f37" stroke-width="2.5" rx="3"/>'
        )
    for i, j in cells:
        marks.append(
            f'<rect x="{left + j * cw - 1}" y="{top + i * ch - 1}" width="{cw + 2}" height="{ch + 2}" '
            'fill="none" stroke="#1a7f37" stroke-width="2.5" rx="2"/>'
        )
    for start, stop, label, color in col_groups:
        marks.append(
            f'<rect x="{left + start * cw - 1}" y="{top - 1}" width="{(stop - start) * cw + 2}" '
            f'height="{n * ch + 2}" fill="none" stroke="{color}" stroke-width="2.5" rx="3"/>'
            f'<text x="{left + (start + stop) * cw / 2:g}" y="{top - 19}" text-anchor="middle" font-size="10.5" '
            f'font-weight="600" fill="{color}">{esc(label)}</text>'
        )
    if border:
        marks.append(
            f'<rect x="{left - 1}" y="{top - 1}" width="{m * cw + 2}" height="{n * ch + 2}" fill="none" '
            f'stroke="{border}" stroke-width="2.5" rx="3"/>'
        )
    if focus:
        marks += [
            f'<rect class="fr fr{focus_from + i}" x="{left - 3.5}" y="{top + i * ch - 3.5}" width="{m * cw + 7}" '
            f'height="{ch + 7}" fill="none" stroke="{FOCUS}" stroke-width="3" rx="4"/>'
            for i in range(n)
        ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
        f'<g stroke="#fff" stroke-width="1">{"".join(rects)}</g>'
        f'<g font-family="{_MONO}" font-size="{font:g}" text-anchor="middle" fill="#1f2328">{"".join(numbers)}</g>'
        f'<g font-family="{_SANS}" font-size="11" fill="#1f2328">{"".join(labels)}</g>{"".join(marks)}</svg>'
    )


@dataclass
class Mat:
    """A titled picture of a table, with its shape written underneath. Create it with `mat(...)`."""

    title: str
    values: np.ndarray
    rows: Sequence[str] | None = None
    cols: Sequence[str] | None = None
    note: str | None = None
    kind: str = "signed"
    hidden: np.ndarray | None = None
    highlight_rows: Iterable[int] = ()
    head: int | None = None
    head_columns: int = 0
    focus: bool = False
    focus_from: int = 0
    new_rows: Iterable[int] = ()
    cells: Iterable[tuple[int, int]] = ()
    cell: tuple[int, int] = (34, 20)

    def render(self, scale: float | None = None) -> str:
        a = np.asarray(self.values, dtype=float)
        n, m = np.atleast_2d(a).shape
        cols = self.cols if self.cols is not None else [str(j) for j in range(m)]
        groups = []
        if self.head_columns:
            size = m // self.head_columns
            groups = [(h * size, (h + 1) * size, f"head {h}", _head_color(h)) for h in range(self.head_columns)]
        svg = matrix_svg(
            a, self.rows, cols, kind=self.kind, scale=scale, hidden=self.hidden,
            highlight_rows=self.highlight_rows, col_groups=groups,
            border=None if self.head is None else _head_color(self.head), focus=self.focus,
            focus_from=self.focus_from, new_rows=self.new_rows, cells=self.cells, cell=self.cell,
        )
        if self.note is not None:
            note = self.note
        elif self.rows is not None:
            note = f"{n} {'row' if n == 1 else 'rows'} × {m} numbers"
        else:
            note = f"{n} rows × {m} columns"
        return (
            f'<figure class="m"><div class="mt">{esc(self.title)}</div>{svg}'
            f'<div class="ms"><b>{_shape(a.shape)}</b>{esc(note)}</div></figure>'
        )


def mat(title: str, values: np.ndarray, rows: Sequence[str] | None = None, cols: Sequence[str] | None = None,
        **options) -> Mat:
    """Picture of a table. Options: note, kind='prob' or 'pixel', hidden, highlight_rows, head, head_columns, focus,
    focus_from, new_rows, cells, cell."""
    return Mat(title, np.asarray(values, dtype=float), rows, cols, **options)


def op(symbol: str, label: str = "") -> str:
    """An operation between two pictures, such as `op('+')` or `op('× W_q', '(8, 4)')`."""
    head = f"<b>{esc(symbol)}</b>" if len(symbol) <= 2 else f'<b class="w">{esc(symbol)}</b><b>→</b>'
    return f'<div class="op">{head}<span>{esc(label)}</span></div>'


def flow(*items: Mat | str, same_scale: bool = False) -> str:
    """Pictures and operations in a row; `same_scale` colors all signed tables on one scale."""
    scale = None
    if same_scale:
        peaks = [
            float(np.abs(i.values[np.isfinite(i.values)]).max())
            for i in items if isinstance(i, Mat) and i.kind == "signed" and np.isfinite(i.values).any()
        ]
        scale = max(peaks) if peaks and max(peaks) > 0 else None
    return '<div class="flow">' + "".join(i.render(scale) if isinstance(i, Mat) else i for i in items) + "</div>"


def group(*mats: Mat) -> str:
    """Several pictures in one box that stays together, e.g. the Q, K and V made from the same input."""
    return '<div class="group">' + "".join(m.render() for m in mats) + "</div>"


def chips(items: Iterable[object]) -> str:
    return '<div class="chips">' + "".join(f'<span class="chip">{esc(str(i))}</span>' for i in items) + "</div>"


# Cards for notebook cells


def card(body: str, title: str = "", lead: str = "") -> str:
    heading = f"<h2>{esc(title)}</h2>" if title else ""
    intro = f'<p class="lead">{lead}</p>' if lead else ""
    return f'{CSS}<div class="tx">{heading}{intro}{body}</div>'


def _display(fragment: str) -> None:
    from IPython.display import HTML, display

    display(HTML(fragment))


def show(*items: Mat | str, title: str = "", same_scale: bool = False) -> None:
    """Show pictures and operations in a row, e.g. show(mat('A', a), op('+'), mat('B', b))."""
    _display(card(flow(*items, same_scale=same_scale), title))


# Step-by-step pages


@dataclass
class _Step:
    label: str
    title: str
    where: tuple[str, ...]
    change: str
    body: str


def _ranges(ks: Iterable[int]) -> str:
    """[5, 6, 7, 9] -> '5–7, 9'."""
    spans: list[list[int]] = []
    for k in sorted(set(ks)):
        if spans and spans[-1][1] == k - 1:
            spans[-1][1] = k
        else:
            spans.append([k, k])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in spans)


def _dn(label: str = "") -> str:
    """A down arrow between two boxes of a drawing, with what flows through it."""
    return f'<div class="dn">↓ {esc(label)}</div>' if label else '<div class="dn">↓</div>'


def _lanes(parts: Iterable[str]) -> str:
    """One colored lane per attention head."""
    return '<div class="lanes2">' + "".join(
        f'<div class="lane2" style="--hc:{_head_color(h)}"><div class="lt">Head {h}</div>{part}</div>'
        for h, part in enumerate(parts)
    ) + "</div>"


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """A small table; the headers and cells are HTML."""
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<table class="t"><tr>{head}</tr>{body}</table>'


def _pbar(p: float) -> str:
    """A probability as a short green bar and a percentage."""
    return f'<span class="pb"><i style="width:{p * 100:.1f}%"></i></span>{p:.0%}'


def _tiny(x: float) -> str:
    return "0" if x == 0 else f"{x:.0e}"


class _Stepper:
    """Steps shown one at a time, next to drawings that light up where each step happens.

    No JavaScript: hidden radio buttons hold the current step (and the row being followed). The Back and Next
    buttons, the numbered circles and the boxes in the drawings are <label>s that check one of them; CSS rules then
    show the matching step and color the drawings. Blue = the current step, orange = gradients flowing backward,
    green = done, stored or updated.
    """

    def __init__(self) -> None:
        self.name = "tx" + uuid.uuid4().hex[:10]
        self.steps: list[_Step] = []
        self.at: dict[str, int] = {}

    @property
    def count(self) -> int:
        return len(self.steps)

    def add(self, key: str, label: str, where: tuple[str, ...], title: str, change: str, body: str,
            py: str) -> None:
        self.steps.append(_Step(label, title, where, change, body + _py(py)))
        self.at[key] = len(self.steps)

    def sid(self, k: int) -> str:
        return f"{self.name}-s{k}"

    def box(self, name: str, main: Iterable[int], also: Iterable[int] = (), *, cls: str = "", zoom: str = "",
            done: bool = False, numbers: bool = True, tip: str = "", back: Iterable[int] = (),
            green: Iterable[int] = (), target: int | None = None, style: str = "") -> str:
        """A drawing box: blue during its steps, orange during `back` steps, green during `green` steps and, with
        `done`, after its last step. Clicking it opens `target`, by default its first step."""
        own = sorted(set(main))
        backward_steps = set(back)
        classes = ["ab", cls, *(f"c{k}" for k in sorted({*own, *also} - backward_steps)),
                   *(f"bk{k}" for k in sorted(backward_steps)), *(f"in{k}" for k in sorted(set(green)))]
        if done:
            classes += [f"pd{j}" for j in range(max(own) + 1, self.count + 1)]
        badge = f'<i class="zl">{zoom}</i>' if zoom else ""
        number = f'<span class="ak">{_ranges(own)}</span>' if numbers else ""
        style_attr = f' style="{style}"' if style else ""
        opens = min(own) if target is None else target
        return (f'<label class="{" ".join(c for c in classes if c)}" for="{self.sid(opens)}"{style_attr} '
                f'title="{esc(tip or "Step " + _ranges(own))}"><span>{esc(name)}{badge}</span>{number}</label>')

    def cell(self, text: str, added: int, read: Iterable[int] = (), tip: str = "") -> str:
        """A square that is empty until step `added` (blue), stored afterwards (green), outlined while read."""
        classes = ["kc", f"c{added}", *(f"in{j}" for j in range(added + 1, self.count + 1)),
                   *(f"rd{k}" for k in sorted(set(read)))]
        return f'<label class="{" ".join(classes)}" for="{self.sid(added)}" title="{esc(tip)}">{esc(text)}</label>'

    def render(self, *, title: str, lead: str, groups: Sequence[tuple[str, Iterable[int]]], drawings: str,
               overview_title: str, overview: str, legend: str, follow: int = 0, picker: str = "") -> str:
        """`follow` > 0 adds that many radio buttons for the row being followed (row 0 is checked), and `picker`
        is the HTML of their labels: `<label for="{name}-f{i}">` inside a `<div class="fbar">`."""
        count, sid = self.count, self.sid

        def dot(k: int) -> str:
            done = " ".join(f"pd{j}" for j in range(k + 1, count + 1))
            tip = "Overview" if k == 0 else f"{k}. {self.steps[k - 1].title}"
            return f'<label class="ps {done}" for="{sid(k)}" title="{esc(tip)}">{"Overview" if k == 0 else k}</label>'

        progress = '<div class="prog">' + "".join(
            f'<div class="pg"><small>{esc(label)}</small><span>{"".join(dot(k) for k in ks)}</span></div>'
            for label, ks in groups
        ) + "</div>"
        radios = "".join(f'<input type="radio" name="{self.name}-s" id="{sid(k)}"{" checked" if k == 0 else ""}>'
                         for k in range(count + 1))
        states = {s for s in ("in", "rd", "bk") if re.search(rf"\b{s}\d+\b", drawings)}
        rules = []
        for k in range(count + 1):
            on = f"#{sid(k)}:checked~"
            rules.append(
                f"{on}.steps>.st{k}{{display:block}}"
                f'{on}.prog label[for="{sid(k)}"]{{background:#0969da;border-color:#0969da;color:#fff;font-weight:700}}'
                f"{on}.prog .pd{k},{on}.arch .pd{k}{{background:#dafbe1;border-color:#4ac26b;color:#116329}}"
            )
            if "in" in states:
                rules.append(f"{on}.arch .in{k}{{background:#dafbe1;border-color:#4ac26b;border-style:solid;"
                             "color:#116329}")
            if "rd" in states:
                rules.append(f"{on}.arch .rd{k}{{outline:2px solid #0969da;outline-offset:1px}}")
            rules.append(
                f"{on}.arch .c{k}{{background:#0969da;border-color:#0969da;border-style:solid;color:#fff}}"
                f"{on}.arch .c{k} .ak{{color:#cfe2ff}}{on}.arch .c{k} i.zl{{background:#fff;color:#0969da}}"
                f"{on}.arch .c{k}::after{{border-top-color:#0969da}}"
            )
            if "bk" in states:
                rules.append(
                    f"{on}.arch .bk{k}{{background:#bc4c00;border-color:#bc4c00;border-style:solid;color:#fff}}"
                    f"{on}.arch .bk{k} .ak{{color:#ffd8b5}}{on}.arch .bk{k} i.zl{{background:#fff;color:#bc4c00}}"
                )
        for i in range(follow):
            fid = f"{self.name}-f{i}"
            radios += f'<input type="radio" name="{self.name}-f" id="{fid}"{" checked" if i == 0 else ""}>'
            rules.append(
                f"#{fid}:checked~.steps .fr{i}{{display:inline}}#{fid}:checked~.steps .fx{i}{{display:block}}"
                f'#{fid}:checked~.fbar label[for="{fid}"]{{background:#fff8c5;border-color:{FOCUS};font-weight:700;'
                f"outline:2px solid {FOCUS}}}"
            )

        def nav(k: int) -> str:
            back = (f'<label class="btn" for="{sid(k - 1)}">◀ Back</label>' if k > 0
                    else '<span class="btn off">◀ Back</span>')
            forward = (f'<label class="btn next" for="{sid(k + 1)}">Next: {k + 1} · {esc(self.steps[k].label)} ▶'
                       "</label>" if k < count
                       else f'<label class="btn next" for="{sid(0)}">Back to the overview ↺</label>')
            where = "Overview" if k == 0 else f"Step {k} of {count}"
            return f'<div class="nav">{back}<span class="at">{where}</span>{forward}</div>'

        def breadcrumb(parts: tuple[str, ...]) -> str:
            return ('<div class="where">You are here: '
                    + " › ".join(f"<b>{esc(part)}</b>" if i == len(parts) - 1 else esc(part)
                                 for i, part in enumerate(parts))
                    + "</div>")

        panels = f'<div class="step st0">{nav(0)}<h3>{esc(overview_title)}</h3>{overview}{nav(0)}</div>'
        panels += "".join(
            f'<div class="step st{k}">{nav(k)}<h3>{k}. {esc(s.title)}</h3>{breadcrumb(s.where)}'
            f'<div class="chg">What changes: <span class="iot">{esc(s.change)}</span></div>{s.body}{nav(k)}</div>'
            for k, s in enumerate(self.steps, 1)
        )
        body = (f"<style>{''.join(rules)}</style>"
                f'<div class="stepper">{radios}{progress}{drawings}{picker}{legend}'
                f'<div class="steps">{panels}</div></div>')
        return card(body, title, lead)


def _page(fragment: str, title: str) -> str:
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{esc(title)}</title></head>"
        f'<body style="margin:16px;background:#f6f8fa">{fragment}</body></html>'
    )


def save_page(fragment: str, path: str | Path, title: str) -> Path:
    """Write one of the HTML fragments above as a standalone page."""
    path = Path(path)
    path.write_text(_page(fragment, title), encoding="utf-8")
    return path


# Pictures of images

CLASS_COLORS = {"square": "#0969da", "plus": "#bf3989", "bar": "#1a7f37"}
SEG_COLORS = ("#ffffff", *(CLASS_COLORS[c] for c in CLASSES))
DET_COLORS = ("#bc4c00", "#8250df")
TRUTH = "#57606a"
HEAT = "#fb8f44"
TINY = (26, 17)
PIXEL_COLS = ("↖", "↗", "↙", "↘")
PLURALS = {"square": "squares", "plus": "pluses", "bar": "bars"}


def _hex(rgb: np.ndarray) -> str:
    r, g, b = (int(round(c)) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _count(k: int, name: str) -> str:
    return f"one {name}" if k == 1 else f"{('two', 'three')[k - 2] if k <= 3 else k} {PLURALS.get(name, name + 's')}"


def _tag(text: str, color: str) -> str:
    return f'<span class="tag" style="background:{color}">{esc(text)}</span>'


def _class_tag(c: int) -> str:
    return _tag(CLASSES[c], CLASS_COLORS[CLASSES[c]])


def fig(title: str, svg: str, note: str = "") -> str:
    """A titled picture, like the tables' pictures; `note` is HTML."""
    below = f'<div class="ms">{note}</div>' if note else ""
    return f'<figure class="m"><div class="mt">{esc(title)}</div>{svg}{below}</figure>'


def image_svg(image: np.ndarray, *, px: int = 22, numbers: bool = False, grid: bool = True, labels: bool = False,
              mask: np.ndarray | None = None, heat: np.ndarray | None = None,
              boxes: Sequence[tuple[np.ndarray, str, str]] = (), outline: int | None = None,
              focus: bool = False) -> str:
    """An 8×8 picture: 1 = black, 0 = white, with the 2×2 patch grid.

    labels: write p0…p15 in the patches. mask: color every pixel by its class instead. heat: one value per patch,
    drawn in orange (where a row looks). boxes: (center x, center y, width, height) as fractions of the image, with a
    color and a label; gray boxes are dashed (the right answer). outline: one patch to outline. focus: outlines that
    the step-by-step page shows for the patch being followed.
    """
    image = np.asarray(image, dtype=float)
    m, side = 4, IMAGE_SIZE * px
    patch = PATCH_SIZE * px
    out = [f'<rect x="{m}" y="{m}" width="{side}" height="{side}" fill="#fff"/>']
    values = np.zeros(N_PATCHES) if heat is None else np.asarray(heat, dtype=float)
    top = float(values.max()) if values.max() > 0 else 1.0
    if heat is not None:                        # under the pixels, so the shapes stay readable
        for p in range(N_PATCHES):
            r, c = divmod(p, GRID)
            if values[p] / top > 0.02:
                out.append(f'<rect x="{m + c * patch}" y="{m + r * patch}" width="{patch}" height="{patch}" '
                           f'fill="{HEAT}" fill-opacity="{0.9 * values[p] / top:.2f}"/>')
    shade = ' fill-opacity="0.8"' if heat is not None else ""
    for i in range(IMAGE_SIZE):
        for j in range(IMAGE_SIZE):
            if mask is not None:
                fill = SEG_COLORS[int(mask[i, j])]
                dark = int(mask[i, j]) > 0
            else:
                t = float(np.clip(image[i, j], 0, 1))
                fill, dark = _hex(_WHITE + (_INK - _WHITE) * t), t > 0.5
            if fill not in ("#fff", "#ffffff"):
                out.append(f'<rect x="{m + j * px}" y="{m + i * px}" width="{px}" height="{px}" fill="{fill}"{shade}/>')
            if numbers:
                out.append(f'<text x="{m + j * px + px / 2:g}" y="{m + i * px + px / 2 + 4:g}" text-anchor="middle" '
                           f'font-size="{px * 0.45:.1f}" fill="{"#fff" if dark else "#8c959f"}">'
                           f"{image[i, j]:.0f}</text>")
    out.append(f'<path d="{"".join(f"M{m + k * px} {m}v{side}M{m} {m + k * px}h{side}" for k in range(1, IMAGE_SIZE))}" '
               'stroke="#d0d7de" stroke-width="0.6"/>')
    if heat is not None:                        # the three biggest shares, in percent
        for p in np.argsort(-values)[:3]:
            r, c = divmod(int(p), GRID)
            out.append(f'<text x="{m + c * patch + patch - 2}" y="{m + r * patch + patch - 3}" text-anchor="end" '
                       f'font-size="{max(8.0, px * 0.6):.1f}" font-weight="700" fill="#953800" '
                       f'style="paint-order:stroke;stroke:#fff;stroke-width:2.5px">{values[p]:.0%}</text>')
    if grid:
        lines = "".join(f"M{m + k * patch} {m}v{side}M{m} {m + k * patch}h{side}" for k in range(1, GRID))
        out.append(f'<path d="{lines}" stroke="#57606a" stroke-width="1.6"/>')
    out.append(f'<rect x="{m}" y="{m}" width="{side}" height="{side}" fill="none" stroke="#57606a" '
               'stroke-width="1.6"/>')
    if labels:
        for p in range(N_PATCHES):
            r, c = divmod(p, GRID)
            out.append(f'<text x="{m + c * patch + 3}" y="{m + r * patch + 10}" font-size="9" font-weight="600" '
                       'fill="#0969da" style="paint-order:stroke;stroke:#fff;stroke-width:3px">'
                       f"p{p}</text>")
    for box, color, text in boxes:
        cx, cy, w, h = (float(v) * side for v in box)
        dash = ' stroke-dasharray="4 3"' if color == TRUTH else ""
        out.append(f'<rect x="{m + cx - w / 2:.1f}" y="{m + cy - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" '
                   f'fill="none" stroke="{color}" stroke-width="2.5"{dash}/>')
        if text:
            y_text = m + cy + h / 2 - 3 if color == TRUTH else m + cy - h / 2 + 10
            out.append(f'<text x="{m + cx - w / 2 + 2:.1f}" y="{y_text:.1f}" font-size="9.5" '
                       f'font-weight="700" fill="{color}" style="paint-order:stroke;stroke:#fff;stroke-width:3px">'
                       f"{esc(text)}</text>")
    for p, cls in ([(outline, "")] if outline is not None else []) + (
            [(p, f"fr fr{FIRST_PATCH + p}") for p in range(N_PATCHES)] if focus else []):
        r, c = divmod(p, GRID)
        class_attr = f' class="{cls}"' if cls else ""
        out.append(f'<rect{class_attr} x="{m + c * patch - 1}" y="{m + r * patch - 1}" '
                   f'width="{patch + 2}" height="{patch + 2}" fill="none" stroke="{FOCUS}" stroke-width="3.5"/>')
    total = side + 2 * m
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" width="{total}" '
            f'height="{total}" font-family="{_SANS}">{"".join(out)}</svg>')


def patches_svg(patches: np.ndarray, *, px: int = 15, gap: int = 12, focus: bool = False) -> str:
    """The 16 patches pulled apart, each in its place in the grid and labeled with its number."""
    cell = PATCH_SIZE * px
    m, below = 4, 12
    out = []
    for p in range(N_PATCHES):
        r, c = divmod(p, GRID)
        x0, y0 = m + c * (cell + gap), m + r * (cell + gap + below)
        for a in range(PATCH_SIZE):
            for b in range(PATCH_SIZE):
                t = float(np.clip(patches[p, a * PATCH_SIZE + b], 0, 1))
                out.append(f'<rect x="{x0 + b * px}" y="{y0 + a * px}" width="{px}" height="{px}" '
                           f'fill="{_hex(_WHITE + (_INK - _WHITE) * t)}" stroke="#d0d7de" stroke-width="0.6"/>')
        out.append(f'<rect x="{x0}" y="{y0}" width="{cell}" height="{cell}" fill="none" stroke="#57606a" '
                   'stroke-width="1.4"/>'
                   f'<text x="{x0 + cell / 2:g}" y="{y0 + cell + 10}" text-anchor="middle" font-size="9.5" '
                   f'fill="#57606a">p{p}</text>')
        if focus:
            out.append(f'<rect class="fr fr{FIRST_PATCH + p}" x="{x0 - 3}" y="{y0 - 3}" width="{cell + 6}" '
                       f'height="{cell + 6}" fill="none" stroke="{FOCUS}" stroke-width="3" rx="2"/>')
    width = 2 * m + GRID * (cell + gap) - gap
    height = 2 * m + GRID * (cell + gap + below) - gap
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{_SANS}">{"".join(out)}</svg>')


def _mini_patch(values: np.ndarray, px: int = 8) -> str:
    """One 2×2 patch, tiny."""
    rects = "".join(
        f'<rect x="{1 + b * px}" y="{1 + a * px}" width="{px}" height="{px}" '
        f'fill="{_hex(_WHITE + (_INK - _WHITE) * float(np.clip(values[a * PATCH_SIZE + b], 0, 1)))}"/>'
        for a in range(PATCH_SIZE) for b in range(PATCH_SIZE)
    )
    side = PATCH_SIZE * px + 2
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {side} {side}" width="{side}" height="{side}">'
            f'{rects}<rect x="0.5" y="0.5" width="{side - 1}" height="{side - 1}" fill="none" stroke="#57606a"/></svg>')


def looks_fig(image: np.ndarray, weights: np.ndarray, title: str, px: int = 13) -> str:
    """Where one row of attention weights looks: the patches in orange, the special rows as percentages."""
    specials = ", ".join(f"{TOKENS[j]} {weights[j]:.0%}" for j in range(FIRST_PATCH))
    return fig(title, image_svg(image, px=px, heat=weights[FIRST_PATCH:]),
               f"patches {weights[FIRST_PATCH:].sum():.0%} · {specials}")


def bars_html(probabilities: np.ndarray, labels: Sequence[str]) -> str:
    """Horizontal bars, largest first; the winner is green."""
    p = np.asarray(probabilities, dtype=float)
    best = int(p.argmax())
    out = []
    for i in np.argsort(-p, kind="stable"):
        on = " on" if i == best else ""
        out.append(
            f'<span class="{on.strip()}">{esc(labels[i])}</span>'
            f'<span class="bar{on}"><i style="width:{p[i] * 100:.1f}%"></i></span>'
            f'<span class="{on.strip()}">{p[i]:.1%}</span>'
        )
    return f'<div class="bars">{"".join(out)}</div>'


def _det_boxes(trace: ForwardTrace, *, all_rows: bool = False) -> list[tuple[np.ndarray, str, str]]:
    """The boxes of the [DET] rows that found something (or of every row), colored by row."""
    out = []
    for r in range(N_DET):
        best = int(trace.det_probabilities[r].argmax())
        if best != NO_OBJECT or all_rows:
            out.append((trace.boxes[r], DET_COLORS[r], f"{TOKENS[1 + r]}: {DET_CLASSES[best]}"))
    return out


def answers_svg(trace: ForwardTrace, *, px: int = 22, truth: Example | None = None) -> str:
    """The mask, colored by class, with the boxes of the [DET] rows that found something; dashed gray = right boxes."""
    boxes = [(b, TRUTH, "") for b in truth.boxes] if truth is not None else []
    mask = trace.seg_probabilities.argmax(axis=-1)
    return image_svg(trace.image, px=px, mask=mask, grid=False, boxes=boxes + _det_boxes(trace))


def truth_svg(example: Example, *, px: int = 22) -> str:
    """The right answers: the mask, colored by class, and the boxes."""
    return image_svg(example.image, px=px, mask=example.mask, grid=False,
                     boxes=[(b, TRUTH, "") for b in example.boxes])


def _picker(name: str, patches: np.ndarray) -> str:
    specials = "".join(f'<label for="{name}-f{i}">[{TOKENS[i]}]</label>' for i in range(FIRST_PATCH))
    grid = "".join(f'<label class="pk" for="{name}-f{FIRST_PATCH + p}" title="patch {p}">'
                   f"{_mini_patch(patches[p])}p{p}</label>" for p in range(N_PATCHES))
    return ('<div class="fbar"><span>Follow one row through every step (yellow outline):</span>'
            f'{specials}<span>or a patch:</span><span class="pkg">{grid}</span></div>')


def _legend(width: int) -> str:
    n = len(TOKENS)
    return (
        '<div class="legend"><span>Tables:</span>'
        '<span><span class="sw" style="background:#b2182b"></span>positive</span>'
        '<span><span class="sw" style="background:#2166ac"></span>negative</span>'
        '<span><span class="sw" style="background:#08306b"></span>high percentage</span>'
        f'<span><span class="sw" style="border:2px solid {FOCUS}"></span>the row you follow</span>'
        f'<span>· Pictures:</span><span><span class="sw" style="background:{HEAT}"></span>where a row looks</span>'
        + "".join(f'<span><span class="sw" style="background:{CLASS_COLORS[c]}"></span>{c}</span>' for c in CLASSES)
        + f"<span>· <b>({n}, {width})</b> = {n} rows (1 [CLS] + {N_DET} [DET] + {N_PATCHES} patches) × {width} "
        "numbers</span></div>"
    )


def _lane(color: str, title: str, body: str) -> str:
    return f'<div class="hl" style="--hc:{color}"><div class="hlt">{title}</div>{body}</div>'


# The forward pass, step by step


def steps_html(model: TinyViT, example: Example) -> str:
    """An overview plus every step of one forward pass, with drawings that show where each step happens."""
    trace = model.forward(example.image)
    image = example.image
    n, width = trace.embeddings.shape
    size = _shape((n, width))
    first = trace.blocks[0]
    n_blocks = len(trace.blocks)
    n_heads = len(first.attention.heads)
    d = first.attention.heads[0].q.shape[1]
    root = float(np.sqrt(d))
    ff = model.blocks[0].w_in.shape[1]
    label = CLASSES[example.label]
    shown = _count(len(example.boxes), label)
    st = _Stepper()
    add, at = st.add, st.at
    patch_rows = list(TOKENS[FIRST_PATCH:])
    det_rows = list(TOKENS[1:FIRST_PATCH])

    def wm(title: str, values: np.ndarray, cols: Sequence[str] | None = None, **options) -> Mat:
        """A table with one row per token, outlined when that row is followed."""
        rows = options.pop("rows", TOKENS)
        return mat(title, values, rows, cols, focus=True, **options)

    def pm(title: str, values: np.ndarray, cols: Sequence[str] | None = None, **options) -> Mat:
        """A table with one row per patch."""
        return mat(title, values, patch_rows, cols, focus=True, focus_from=FIRST_PATCH, **options)

    def per_row(render: Callable[[int], str]) -> str:
        return "".join(f'<div class="fx fx{i}">{render(i)}</div>' for i in range(n))

    def row_name(i: int) -> str:
        return f"[{TOKENS[i]}]" if i < FIRST_PATCH else f"patch {i - FIRST_PATCH}"

    def weights_mat(head: HeadTrace, title: str = "Attention weights") -> Mat:
        return wm(title, head.weights, TOKENS, kind="prob", note="each row adds up to 100%", cell=TINY)

    whole = "A · the whole ViT"

    # Image → rows
    add("image", "Image", (whole, "image"), "The image: one number per pixel", "picture → (8, 8)",
        _p(f"A computer sees a grayscale picture as a table of numbers, one per pixel: 0 is white, 1 is black. Ours has "
           f"{IMAGE_SIZE}×{IMAGE_SIZE} = {IMAGE_SIZE ** 2} pixels and shows {shown}. A real ViT reads color photos, "
           "usually 224×224 pixels with 3 numbers each (red, green, blue): 150,528 numbers.")
        + flow(fig("The image", image_svg(image, px=26)), op("="),
               mat("Pixel values", image, [f"row {i}" for i in range(IMAGE_SIZE)], [str(j) for j in range(IMAGE_SIZE)],
                   kind="pixel", note="8 rows × 8 columns of pixels", cell=(24, 20))),
        "example.image")
    add("patches", "Patches", (whole, "cut into patches"), f"Cut the image into {N_PATCHES} patches",
        f"(8, 8) → {N_PATCHES} patches of {PATCH_SIZE}×{PATCH_SIZE}",
        _p("A transformer reads a list of tokens. ViT's idea: cut the image into small squares, the <b>patches</b>, "
           f"and let every patch play the role of a word. Our patches are {PATCH_SIZE}×{PATCH_SIZE} pixels, so the "
           f"image becomes a {GRID}×{GRID} grid of {N_PATCHES} patches, numbered left to right, then top to bottom.")
        + _p("ViT-Base cuts a 224×224 photo into 16×16-pixel patches: a 14×14 grid of 196 patches. Hence the title of "
             "the ViT paper, <i>An Image is Worth 16x16 Words</i>.", "hint")
        + flow(fig("The image and its patch grid", image_svg(image, px=26, labels=True, focus=True)),
               op("cut", "along the grid"), fig(f"{N_PATCHES} patches, pulled apart", patches_svg(trace.patches,
                                                                                               focus=True))),
        "patchify(example.image)")

    def flatten_line(i: int) -> str:
        if i < FIRST_PATCH:
            return _p(f"You are following <b>{row_name(i)}</b>. It is not a patch: it joins the table two steps "
                      "later. Pick a patch above to see it flattened.", "hint")
        p = i - FIRST_PATCH
        values = ", ".join(f"{v:g}" for v in trace.patches[p])
        return (f'<div class="calc"><span class="hint">Patch {p} (pick another row above):</span> '
                f"{_mini_patch(trace.patches[p], 12)} → [{values}]</div>")

    add("flatten", "Flatten", (whole, "cut into patches"), f"Flatten each patch into a row of {PATCH_PIXELS} numbers",
        f"{N_PATCHES} patches → {_shape(trace.patches.shape)}",
        _p("Read each patch like a book, top-left ↖, top-right ↗, bottom-left ↙, bottom-right ↘, and you get "
           f"{PATCH_PIXELS} numbers. Stack the {N_PATCHES} patches and you get a table with <b>one row per patch</b>: "
           f"{_shape(trace.patches.shape)}. This is the image's version of a sentence: a list of tokens, except that "
           "every token is made of numbers from the start.")
        + per_row(flatten_line)
        + flow(fig(f"{N_PATCHES} patches", patches_svg(trace.patches, focus=True)), op("flatten", "each patch"),
               pm("Patch table", trace.patches, PIXEL_COLS, kind="pixel", cell=TINY)),
        "trace.patches   # = patchify(example.image)")
    add("embed", "× W_patch", (whole, "patch embedding"), f"Patch embedding: {PATCH_PIXELS} numbers → {width}",
        f"{_shape(trace.patches.shape)} × ({PATCH_PIXELS}, {width}) → {_shape(trace.patch_vectors.shape)}",
        _p("A language model looks up each word's vector in a table. Patches don't come from a fixed list, so ViT "
           f"<b>multiplies</b> every patch row by one learned matrix, W_patch: {PATCH_PIXELS} numbers in, {width} out, "
           "the same matrix for every patch. Each result is that patch's <b>vector</b>.")
        + _p("Libraries often write this as a convolution whose kernel and stride are the patch size; it is the same "
             "multiplication. An empty patch (all 0) becomes a row of 0s; the next-but-one step still tells the empty "
             "patches apart by their position.", "hint")
        + flow(pm("Patch table", trace.patches, PIXEL_COLS, kind="pixel", cell=TINY), op("× W_patch",
                                                                                        f"({PATCH_PIXELS}, {width})"),
               pm("Patch vectors", trace.patch_vectors, cell=SMALL),
               mat("W_patch (learned)", model.w_patch, PIXEL_COLS, note=f"{PATCH_PIXELS} pixels × {width} numbers",
                   cell=SMALL)),
        "trace.patch_vectors   # = trace.patches @ model.w_patch")
    specials = np.vstack([model.cls_token, model.det_tokens])
    add("special", "+ CLS, DET", (whole, "+ [CLS], [DET1], [DET2]"),
        "Put three learned rows in front: [CLS], [DET1], [DET2]", f"{_shape(trace.patch_vectors.shape)} → {size}",
        _p("These rows are not parts of the image. They are learned in training and are the same for every image. "
           "Through attention they <b>collect</b> what they need from the patches, and at the end each kind of row is "
           "read by its own head:")
        + "<ul><li><b>[CLS]</b> (“class”) answers <i>what kind of shape is this?</i> This is how ViT classifies "
          "images.</li>"
          f"<li><b>[DET1]</b> and <b>[DET2]</b> each report one <b>object</b>: its class and its box. They work like "
          f"the <i>object queries</i> of DETR and the detection tokens of YOLOS. {N_DET} rows, so at most {N_DET} "
          "objects.</li>"
          "<li>The <b>patch rows</b> keep their place, and each one reports the classes of its own 4 pixels: "
          "<b>segmentation</b>.</li></ul>"
        + flow(mat("Learned rows", specials, TOKENS[:FIRST_PATCH], focus=True, cell=SMALL), op("on top of"),
               pm("Patch vectors", trace.patch_vectors, cell=SMALL), op("="), wm("Tokens", trace.tokens, cell=SMALL)),
        "trace.tokens   # = np.vstack([model.cls_token, model.det_tokens, trace.patch_vectors])")
    add("position", "+ Position", (whole, "+ position"), "Add where each row is", f"{size} + {size} → {size}",
        _p("Attention compares rows by their content only, so on its own it would not know <b>where</b> a patch is: a "
           "shuffled image would look the same. So every row adds its own learned <b>position vector</b>: patch 0's "
           "comes to mean “top-left corner”, patch 15's “bottom-right”. The result, <code>x</code>, enters block 1. "
           f"From here on, the table stays {size} until the heads.")
        + flow(wm("Tokens", trace.tokens, cell=SMALL), op("+"),
               wm("Position vectors", trace.position_vectors, cell=SMALL), op("="), wm("x", trace.embeddings,
                                                                                     cell=SMALL),
               same_scale=True),
        "trace.embeddings   # = trace.tokens + model.position_embeddings")

    # Block 1, every operation
    b1 = (whole, "encoder block 1")
    heads_c = (*b1, "B · multi-head attention", "C · every head, at the same time")
    heads = first.attention.heads
    add("b1_norm1", "Normalize", (*b1, "B · normalize"), "Normalize each row", f"{size} → {size}",
        _p("A block starts by rescaling each row on its own to average 0 and spread 1 (<i>layer normalization</i>). "
           "Nothing moves between rows; this only keeps the numbers in a steady range.")
        + flow(wm("Before: x", trace.embeddings, cell=SMALL), op("normalize", "each row"),
               wm("After: x_norm", first.normalized, cell=SMALL)),
        "trace.blocks[0].normalized")
    add("b1_qkv", "Q K V", (*heads_c, "make Q, K, V"), "Every head makes Q, K and V, at the same time",
        f"{size} → each head: Q, K, V {_shape((n, d))}",
        _p(f"<b>Q</b> = what a row is looking for. <b>K</b> = how a row describes itself. <b>V</b> = what a row "
           f"hands over. Every head multiplies the <b>same input</b> by its <b>own</b> three ({width}, {d}) matrices: "
           f"({n}, {width}) × ({width}, {d}) → ({n}, {d}). This is exactly what a GPT block does with words.")
        + flow(wm("x_norm: the same input for every head", first.normalized, cell=SMALL), op("→", "to every head"),
               _lanes(group(wm("Q", hd.q, cell=TINY), wm("K", hd.k, cell=TINY), wm("V", hd.v, cell=TINY))
                      for hd in heads)),
        "trace.blocks[0].attention.heads[h].q   # also .k and .v; h = head number")

    def dot_lines(i: int) -> str:
        head = heads[0]
        best = int(np.argmax(np.where(np.arange(n) == i, -np.inf, head.scores[i])))
        rows = []
        for j in dict.fromkeys([i, 0, best]):
            terms = " + ".join(f"({_num(a)}×{_num(b)})" for a, b in zip(head.q[i], head.k[j]))
            total = float(head.q[i] @ head.k[j])
            rows.append(f"Q({esc(TOKENS[i])})·K({esc(TOKENS[j])}) = {terms} ≈ {_num(total, 3)} → ÷ {root:.2f} = "
                        f"<b>{_num(total / root, 3)}</b>")
        return (f'<div class="calc"><span class="hint">Worked out for head 0, the row of {row_name(i)} (pick another '
                f"row above), with itself, [CLS] and its best match:</span><br>{'<br>'.join(rows)}</div>")

    add("b1_scores", "Scores", (*heads_c, f"Q·Kᵀ ÷ √{d}"), "Compare every pair of rows: Q · K, with no mask",
        f"Q, K {_shape((n, d))} → scores {_shape((n, n))}",
        _p("For each pair of rows, multiply the looking row's Q by the other row's K, number by number, and add up: a "
           f"<b>dot product</b>. Divide by √{d} ≈ {root:.2f} to keep the numbers moderate. <b>Row</b> = the one "
           "looking; <b>column</b> = the one looked at.")
        + _note("<b>No mask.</b> In a language model, a word may not look at the words after it: they aren't written "
                "yet. An image is all there at once, so every row may look at every row; patch 0 can look at patch 15, "
                "and [CLS] can look at everything. That is the only difference inside the block.")
        + per_row(dot_lines)
        + _lanes(flow(wm("Q", hd.q, cell=TINY), op("·"), wm("K", hd.k, cell=TINY), op(f"÷ {root:.2f}", "every pair"),
                      wm("Scores", hd.scores, TOKENS, note="row looks at column", cell=TINY)) for hd in heads),
        "trace.blocks[0].attention.heads[h].scores")

    def looks_lines(block_index: int) -> Callable[[int], str]:
        def render(i: int) -> str:
            block = trace.blocks[block_index]
            return ('<div class="flow">' + "".join(
                looks_fig(image, hd.weights[i], f"Head {h}: where {row_name(i)} looks")
                for h, hd in enumerate(block.attention.heads)) + "</div>")
        return render

    add("b1_softmax", "Softmax", (*heads_c, "softmax"), "Softmax: turn each row into percentages",
        f"scores → weights {_shape((n, n))}",
        _p("Softmax makes every row positive and adding up to 100%: take e to the power of each score, then divide by "
           "the row's total. Each row now says how much it takes from every row. Below, the row you follow is drawn "
           "on the image: the more orange a patch, the more this row looks at it.")
        + per_row(looks_lines(0))
        + _lanes(flow(wm("Scores", hd.scores, TOKENS, note="row looks at column", cell=TINY), op("softmax", "each row"),
                      weights_mat(hd)) for hd in heads),
        "trace.blocks[0].attention.heads[h].weights")

    def mix_lines(i: int) -> str:
        head = heads[0]
        top = np.argsort(-head.weights[i])[:4]
        lines = "<br>".join(f"{head.weights[i, j]:.0%} × V({esc(TOKENS[j])})" for j in top)
        rest = 1 - float(head.weights[i, top].sum())
        return (f'<div class="calc"><span class="hint">Head 0, the row of {row_name(i)}: its biggest shares '
                f"(pick another row above)</span><br>{lines}<br>+ {rest:.0%} spread over the other {n - 4} rows"
                f"<br>= output row [{', '.join(_num(v) for v in head.context[i])}]</div>")

    add("b1_mix", "Mix V", (*heads_c, "× V"), "Collect: mix the V vectors with the percentages",
        f"weights {_shape((n, n))} × V {_shape((n, d))} → output {_shape((n, d))}",
        _p("Each row's output is a mix of all the V vectors, using its row of percentages. This is the moment "
           "information moves between rows: [CLS] and the [DET] rows pick up what the patches contain, and every patch "
           "learns about the others.")
        + per_row(mix_lines)
        + _lanes(flow(weights_mat(hd), op("×"), wm("V", hd.v, cell=TINY), op("="),
                      wm(f"Head {h} output", hd.context, head=h, cell=TINY))
                 for h, hd in enumerate(heads)),
        "trace.blocks[0].attention.heads[h].context")
    glue_items: list[Mat | str] = []
    for h, hd in enumerate(heads):
        if h:
            glue_items.append(op("‖", "side by side"))
        glue_items.append(wm(f"Head {h} output", hd.context, head=h, cell=TINY))
    add("b1_glue", "Glue", (*b1, "B · multi-head attention", "C · concat"), "Glue the heads side by side",
        f"{n_heads} × {_shape((n, d))} → {size}",
        _p("The heads meet for the first time: " + ", ".join(
            f"columns {h * d}–{(h + 1) * d - 1} come from head {h}" for h in range(n_heads)) + ".")
        + flow(*glue_items, op("="), wm("Glued", first.attention.joined, head_columns=n_heads, cell=SMALL)),
        "trace.blocks[0].attention.joined")
    add("b1_wo", "× W_o", (*b1, "B · multi-head attention", "C · linear W_o"), "Mix the heads' results with W_o",
        f"{size} × ({width}, {width}) → {size}",
        _p("One more matrix mixes what the heads found into one <b>attention update</b> per row.")
        + flow(wm("Glued", first.attention.joined, head_columns=n_heads, cell=SMALL),
               op("× W_o", f"({width}, {width})"), wm("Attention update", first.attention.output, cell=SMALL)),
        "trace.blocks[0].attention.output")
    add("b1_add1", "Add back", (*b1, "B · ⊕ add"), "Add the update to the input (residual connection)",
        f"{size} + {size} → {size}",
        _p("The update is <b>added</b> to the block's input; it does not replace it. In drawing B, the gray line on the "
           "right carries the input around the attention box to this ⊕.")
        + flow(wm("x", trace.embeddings, cell=SMALL), op("+"), wm("Attention update", first.attention.output,
                                                                  cell=SMALL),
               op("="), wm("After attention", first.after_attention, cell=SMALL), same_scale=True),
        "trace.blocks[0].after_attention")
    add("b1_norm2", "Normalize", (*b1, "B · normalize (second)"), "Normalize again", f"{size} → {size}",
        _p("The second half of the block starts like the first: each row is rescaled to average 0 and spread 1.")
        + flow(wm("After attention", first.after_attention, cell=SMALL), op("normalize", "each row"),
               wm("Normalized", first.ff_input, cell=SMALL)),
        "trace.blocks[0].ff_input")
    expanded = first.ff_input @ model.blocks[0].w_in
    add("b1_ff", "Feed-forward", (*b1, "B · feed-forward"), f"Feed-forward: {width} → {ff} → ReLU → {width}",
        f"{size} → {_shape((n, ff))} → {size}",
        _p(f"Now every row works <b>alone</b>, with the same small network: expand to {ff} numbers (× W_in), set the "
           f"negative ones to 0 (ReLU), and shrink back to {width} (× W_out). Rows don't look at each other here.")
        + flow(wm("Normalized", first.ff_input, cell=SMALL), op("× W_in", f"({width}, {ff})"),
               wm("Expanded", expanded, cell=TINY), op("ReLU", "negatives → 0"),
               wm("After ReLU", first.ff_hidden, cell=TINY), op("× W_out", f"({ff}, {width})"),
               wm("Feed-forward update", first.ff_output, cell=SMALL)),
        "trace.blocks[0].ff_output")
    add("b1_add2", "Add back", (*b1, "B · ⊕ add (second)"), "Add back: block 1 is done", f"{size} + {size} → {size}",
        _p("Add the feed-forward update, using the second shortcut in drawing B. This is block 1's output: the same "
           "shape as its input, but every row now carries information from the other rows.")
        + flow(wm("After attention", first.after_attention, cell=SMALL), op("+"),
               wm("Feed-forward update", first.ff_output, cell=SMALL), op("="),
               wm("Block 1 output", first.output, cell=SMALL), same_scale=True),
        "trace.blocks[0].output")

    # Later blocks, three steps each
    for b in range(1, n_blocks):
        block, previous = trace.blocks[b], trace.blocks[b - 1].output
        here = (whole, f"encoder block {b + 1}")
        add(f"b{b + 1}_heads", "Heads", (*here, "B · normalize, multi-head attention", "C · every head"),
            f"Block {b + 1}: normalize, then every head looks again", f"{size} → {n_heads} × {_shape((n, d))}",
            _p(f"Block {b + 1} repeats steps {at['b1_norm1']}–{at['b1_add2']} with <b>its own</b> weights, on the "
               "updated rows. Its heads look differently from block 1's; follow [CLS], [DET1] or [DET2] to see where "
               "they look now.")
            + per_row(looks_lines(b))
            + _lanes(flow(weights_mat(hd), op("× V"), wm(f"Head {h} output", hd.context, head=h, cell=TINY))
                     for h, hd in enumerate(block.attention.heads)),
            f"trace.blocks[{b}].attention.heads[h].weights")
        add(f"b{b + 1}_glue", "Glue + add", (*here, "B · multi-head attention", "C · concat, linear W_o", "B · ⊕ add"),
            f"Block {b + 1}: glue, mix with W_o, add back", f"{n_heads} × {_shape((n, d))} → {size}",
            flow(wm("Glued", block.attention.joined, head_columns=n_heads, cell=SMALL),
                 op("× W_o", f"({width}, {width})"), wm("Attention update", block.attention.output, cell=SMALL))
            + flow(wm(f"Block {b} output", previous, cell=SMALL), op("+"),
                   wm("Attention update", block.attention.output, cell=SMALL), op("="),
                   wm("After attention", block.after_attention, cell=SMALL), same_scale=True),
            f"trace.blocks[{b}].after_attention")
        add(f"b{b + 1}_ff", "Feed-forward", (*here, "B · normalize, feed-forward, ⊕ add"),
            f"Block {b + 1}: feed-forward, then add back", f"{size} → {size}",
            _p("Normalize, expand, ReLU and shrink, with every row on its own, then add the update.")
            + flow(wm("After attention", block.after_attention, cell=SMALL), op("+"),
                   wm("Feed-forward update", block.ff_output, cell=SMALL), op("="),
                   wm(f"Block {b + 1} output", block.output, cell=SMALL), same_scale=True),
            f"trace.blocks[{b}].output")

    # The heads
    hidden = trace.hidden
    add("final_norm", "Normalize", (whole, "normalize, split the rows"),
        "Normalize one last time, then split the rows by kind", f"{size} → (1, {width}) + (2, {width}) + (16, {width})",
        _p("Both blocks are done. Every row is normalized a final time. Then each kind of row goes to its own head: "
           "the [CLS] row to classification, the [DET] rows to detection and the patch rows to segmentation. All three "
           "read the <b>same</b> encoder output; only the rows they read and their small final weights differ.")
        + flow(wm(f"Block {n_blocks} output", trace.blocks[-1].output, cell=SMALL), op("normalize", "each row"),
               wm("Final rows", hidden, cell=SMALL), op("split"),
               mat("[CLS] row", hidden[:1], TOKENS[:1], focus=True, cell=SMALL),
               mat("[DET] rows", hidden[1:FIRST_PATCH], det_rows, focus=True, focus_from=1, cell=SMALL),
               pm("Patch rows", hidden[FIRST_PATCH:], cell=SMALL)),
        "trace.hidden   # [0] → class head, [1:3] → detection head, [3:] → segmentation head")
    p = trace.class_probabilities
    best = int(p.argmax())
    add("cls", "Class", (whole, "D · class head"), "Classification: the [CLS] row becomes one score per class",
        f"(1, {width}) × ({width}, {len(CLASSES)}) → {len(CLASSES)} probabilities",
        _p(f"Only the [CLS] row is used here. Multiply it by W_class, one column per class, then softmax: "
           f"<b>{esc(CLASSES[best])}</b>, {p[best]:.1%}. The other {n - 1} rows are ignored by this head. [CLS] could "
           "answer because, in every block, it collected information from the patches through attention.")
        + flow(mat("[CLS] row", hidden[:1], TOKENS[:1], focus=True, cell=SMALL),
               op("× W_class", f"({width}, {len(CLASSES)})"),
               mat("Scores", trace.class_logits[None], TOKENS[:1], list(CLASSES)), op("softmax"),
               mat("Probabilities", trace.class_probabilities[None], TOKENS[:1], list(CLASSES), kind="prob"))
        + bars_html(p, CLASSES),
        "trace.class_probabilities")
    add("det_class", "Det: class", (whole, "D · detection head"),
        "Detection ①: each [DET] row names the class it found, or “no object”",
        f"({N_DET}, {width}) × ({width}, {len(DET_CLASSES)}) → ({N_DET}, {len(DET_CLASSES)}) probabilities",
        _p(f"Each [DET] row gets {len(DET_CLASSES)} scores: the {len(CLASSES)} classes plus <b>no object</b>. There are "
           f"always {N_DET} [DET] rows, but an image may hold fewer objects; then a row should answer “no object”. "
           "Softmax turns each row's scores into probabilities.")
        + flow(mat("[DET] rows", hidden[1:FIRST_PATCH], det_rows, focus=True, focus_from=1, cell=SMALL),
               op("× W_det_class", f"({width}, {len(DET_CLASSES)})"),
               mat("Scores", trace.det_logits, det_rows, list(DET_CLASSES)), op("softmax", "each row"),
               mat("Probabilities", trace.det_probabilities, det_rows, list(DET_CLASSES), kind="prob"))
        + '<div class="compare">' + "".join(
            f"<div><h4>[{TOKENS[1 + r]}]</h4>{bars_html(trace.det_probabilities[r], DET_CLASSES)}</div>"
            for r in range(N_DET)) + "</div>",
        "trace.det_probabilities")
    box_rows = [
        [_tag(TOKENS[1 + r], DET_COLORS[r]), esc(DET_CLASSES[int(trace.det_probabilities[r].argmax())]),
         f"({_num(trace.boxes[r, 0] * IMAGE_SIZE, 1)}, {_num(trace.boxes[r, 1] * IMAGE_SIZE, 1)})",
         f"{_num(trace.boxes[r, 2] * IMAGE_SIZE, 1)} × {_num(trace.boxes[r, 3] * IMAGE_SIZE, 1)}"]
        for r in range(N_DET)
    ]
    add("det_box", "Det: box", (whole, "D · detection head"), "Detection ②: each [DET] row draws a box",
        f"({N_DET}, {width}) → MLP → ({N_DET}, 4) → boxes",
        _p(f"A small network (an <i>MLP</i>, as in DETR) turns each [DET] row into 4 numbers: {width} → {ff} → ReLU → "
           "4. A <b>sigmoid</b> squeezes each one between 0 and 1: the box's center x, center y, width and height, as "
           f"fractions of the image. Times {IMAGE_SIZE} gives pixels. Each [DET] row has its own color in the picture.")
        + flow(mat("[DET] rows", hidden[1:FIRST_PATCH], det_rows, focus=True, focus_from=1, cell=SMALL),
               op("× W_box_in, ReLU", f"({width}, {ff})"), mat("Hidden", trace.box_hidden, det_rows, cell=TINY),
               op("× W_box_out", f"({ff}, 4)"), mat("Box scores", trace.box_logits, det_rows, ["x", "y", "w", "h"]),
               op("sigmoid"), mat("Boxes", trace.boxes, det_rows, ["x", "y", "w", "h"], note="fractions of the image"))
        + flow(_table(["row", "class", "center (pixels)", "size (pixels)"], box_rows),
               fig("The boxes", image_svg(image, px=24, boxes=_det_boxes(trace, all_rows=True)))),
        "trace.boxes * 8   # in pixels")
    per_patch = hidden[FIRST_PATCH:] @ model.w_seg
    mask = trace.seg_probabilities.argmax(axis=-1)
    seg_cols = [f"{a}{c}" for a in PIXEL_COLS for c in range(len(SEG_CLASSES))]
    add("seg", "Segment", (whole, "D · segmentation head"), "Segmentation: every patch row gives its 4 pixels a class",
        f"(16, {width}) × ({width}, 16) → (8, 8, 4) → mask (8, 8)",
        _p(f"Each patch row is multiplied by W_seg: {width} numbers in, 16 out = {PATCH_PIXELS} pixels × "
           f"{len(SEG_CLASSES)} classes (0 background, 1 square, 2 plus, 3 bar). Put every patch's pixels back in "
           "their place, the reverse of step 3, and take softmax over the classes of every pixel. Each pixel's most "
           "likely class is the <b>mask</b>.")
        + _p("Real ViT segmenters (SETR, Segmenter) make one prediction per 16×16 patch and then enlarge it to the "
             "full image (upsampling), so their raw outlines follow the patch grid; better decoders sharpen them.",
             "hint")
        + flow(pm("Patch rows", hidden[FIRST_PATCH:], cell=TINY), op("× W_seg", f"({width}, 16)"),
               pm("Pixel scores", per_patch, seg_cols, cell=TINY, note="16 patches × (4 pixels × 4 classes)"))
        + flow(op("put the pixels back, softmax"), *(
            mat(f"P({name})", trace.seg_probabilities[..., c], None, None, kind="prob", cell=(22, 16),
                note="8 × 8 pixels") for c, name in enumerate(SEG_CLASSES)),
            op("most likely"), fig("Mask", image_svg(image, px=20, mask=mask, grid=False))),
        "trace.seg_probabilities.argmax(axis=-1)   # the mask")
    prediction = predict(trace)
    answer_rows = [
        ["classification", "[CLS]", f"{_class_tag(prediction.label)} {prediction.probability:.0%}",
         _class_tag(example.label)],
        ["detection", "[DET1], [DET2]", " ".join(f"{_tag(TOKENS[1 + dt.row], DET_COLORS[dt.row])} "
                                                 f"{esc(CLASSES[dt.label])} {dt.probability:.0%}"
                                                 for dt in prediction.detections) or "nothing",
         f"{len(example.boxes)} × {esc(label)}"],
        ["segmentation", "16 patch rows",
         f"{int((prediction.mask == example.mask).sum())} of 64 pixels right", "the mask"],
    ]
    add("answers", "Answers", (whole, "three answers"), "Three answers from one forward pass",
        "one image → class, boxes, mask",
        _p("One pass through the encoder, three readouts. The picture shows the mask in class colors and each [DET] "
           "row's box; dashed gray boxes are the right answers.")
        + flow(fig("Input", image_svg(image, px=22)), op("one forward pass"),
               fig("Answers", answers_svg(trace, truth=example)), fig("Right answers", truth_svg(example)))
        + _table(["task", "rows read", "answer", "right answer"], answer_rows)
        + _note("<b>Compared with a GPT-style language model:</b> the blocks are the same, but there is <b>no mask</b> "
                "(every patch sees every patch), there is <b>no loop</b> (the whole image goes through once, so there "
                "is nothing to cache) and the readout is <b>per kind of row</b> instead of “the next word”.")
        + _p('Next: how these weights were learned, in <a href="vit_training.html">training, step by step</a>, and '
             'more new images in <a href="vit_inference.html">inference</a>.'),
        "predict(trace)   # .label, .mask, .detections")

    # Drawings A-D. A box is blue while one of its steps is shown; boxes in drawing A turn green once done.
    box = st.box
    later = [(at[f"b{b}_heads"], at[f"b{b}_glue"], at[f"b{b}_ff"]) for b in range(2, n_blocks + 1)]
    later_heads, later_glue, later_ff = ([x[i] for x in later] for i in range(3))
    block_steps = [list(range(at["b1_norm1"], at["b1_add2"] + 1)), *([*x] for x in later)]
    head_steps = [at["cls"], at["det_class"], at["det_box"], at["seg"]]
    drawing_a = (
        '<div class="az"><h5><i class="zl">A</i>The whole ViT</h5><div class="sub">top to bottom</div>'
        + box("Image: 8×8 pixels", [at["image"]], done=True) + _dn("(8, 8)")
        + box("Cut into patches, flatten", [at["patches"], at["flatten"]], done=True)
        + _dn(_shape(trace.patches.shape))
        + box("Patch embedding: × W_patch", [at["embed"]], done=True) + _dn(_shape(trace.patch_vectors.shape))
        + box("+ [CLS], [DET1], [DET2]", [at["special"]], done=True) + _dn(size)
        + box("+ Position", [at["position"]], done=True) + _dn(size)
        + "".join(box(f"Encoder block {b + 1}", ks, cls="blk", zoom="B", done=True) + _dn(size)
                  for b, ks in enumerate(block_steps))
        + box("Normalize, split the rows", [at["final_norm"]], done=True) + _dn()
        + box("Three heads", head_steps, zoom="D", done=True) + _dn()
        + box("Class, boxes, mask", [at["answers"]], done=True)
        + "</div>"
    )
    later_note = (f" Block 2: steps {_ranges(x for t in later for x in t)}." if later else "")
    drawing_b = (
        '<div class="az"><h5><i class="zl">B</i>Inside an encoder block</h5>'
        f'<div class="sub">The same as a GPT block, without the mask. Numbers are block 1\'s steps.{later_note}</div>'
        f'<div class="bgrid"><div class="pill">block input {size}</div>{_dn()}'
        + box("Normalize", [at["b1_norm1"]], later_heads) + _dn()
        + box("Multi-head attention", range(at["b1_qkv"], at["b1_wo"] + 1), [*later_heads, *later_glue], zoom="C")
        + _dn()
        + box("⊕ Add", [at["b1_add1"]], later_glue) + _dn()
        + box("Normalize", [at["b1_norm2"]], later_ff) + _dn()
        + box(f"Feed-forward: {width} → {ff} → {width}", [at["b1_ff"]], later_ff) + _dn()
        + box("⊕ Add", [at["b1_add2"]], later_ff) + _dn()
        + f'<div class="pill">block output {size}</div>'
        '<div class="rail" style="grid-row:1 / 8;margin:8px 0 11px" title="shortcut: the input is added back"></div>'
        '<div class="rail" style="grid-row:8 / 14;margin:6px 0 11px" title="shortcut: added back again"></div>'
        "</div></div>"
    )
    qkv, sc, sm, mx = (at[k] for k in ("b1_qkv", "b1_scores", "b1_softmax", "b1_mix"))

    def head_lane(h: int) -> str:
        return (
            f'<div class="hl" style="--hc:{_head_color(h)}"><div class="hlt">Head {h}</div><div class="hgrid">'
            + box("Q", [qkv], [sc, *later_heads], cls="mini", numbers=False, tip=f"Step {qkv}: make Q; used in step {sc}")
            + box("K", [qkv], [sc, *later_heads], cls="mini", numbers=False, tip=f"Step {qkv}: make K; used in step {sc}")
            + box("V", [qkv], [mx, *later_heads], cls="mini", numbers=False,
                  tip=f"Step {qkv}: make V; it waits until step {mx}")
            + f'<div class="dn span2">↓</div><div class="vr c{mx}" style="grid-row:2 / 9" title="V waits"></div>'
            + box(f"Q·Kᵀ ÷ √{d}", [sc], later_heads, cls="span2") + '<div class="dn span2">↓</div>'
            + f'<div class="nomask span2" title="An image is all there at once: every row sees all {n} rows">'
              "<s>mask</s>: sees all rows</div>"
            + '<div class="dn span2">↓</div>'
            + box("Softmax", [sm], later_heads, cls="span2") + '<div class="dn span2">↓</div>'
            + box("× V", [mx], later_heads, cls="span3")
            + "</div></div>"
        )

    drawing_c = (
        '<div class="az wide"><h5><i class="zl">C</i>Inside multi-head attention</h5>'
        '<div class="sub">Where Q, K and V live. The heads work side by side.</div>'
        f'<div class="pill">normalized input {size}, to every head</div>{_dn()}'
        + '<div class="lanes3">' + "".join(head_lane(h) for h in range(n_heads)) + "</div>"
        + '<div class="dn">↓ glue ↓</div>'
        + box("Concat: glue the heads", [at["b1_glue"]], later_glue) + _dn(size)
        + box("Linear: W_o", [at["b1_wo"]], later_glue) + _dn()
        + f'<div class="pill">attention update {size}</div></div>'
    )
    drawing_d = (
        '<div class="az heads"><h5><i class="zl">D</i>The three heads</h5>'
        '<div class="sub">Each kind of row is read by its own small head.</div>'
        f'<div class="pill">final rows {size}</div>{_dn("split the rows")}'
        '<div class="lanes3 tight">'
        + _lane(CLASS_COLORS["square"], f"[CLS] row<br>(1, {width})",
                box("× W_class", [at["cls"]]) + _dn() + box("Softmax", [at["cls"]]) + _dn()
                + '<div class="pill">class</div>')
        + _lane(DET_COLORS[0], f"[DET] rows<br>({N_DET}, {width})",
                box("Class: × W, softmax", [at["det_class"]]) + '<div class="dn">and</div>'
                + box("Box: MLP, sigmoid", [at["det_box"]]) + _dn() + f'<div class="pill">{N_DET} × class + box</div>')
        + _lane(CLASS_COLORS["bar"], f"patch rows<br>({N_PATCHES}, {width})",
                box("× W_seg", [at["seg"]]) + _dn() + box("Pixels back in place", [at["seg"]]) + _dn()
                + box("Softmax", [at["seg"]]) + _dn() + '<div class="pill">mask (8, 8)</div>')
        + "</div></div>"
    )
    arch = f'<div class="arch">{drawing_a}{drawing_b}{drawing_c}{drawing_d}</div>'
    groups: list[tuple[str, Iterable[int]]] = [
        ("start", [0]),
        ("image → rows", range(1, at["b1_norm1"])),
        ("block 1", range(at["b1_norm1"], at["b1_add2"] + 1)),
        *((f"block {b}", list(t)) for b, t in enumerate(later, start=2)),
        ("heads", range(at["final_norm"], st.count + 1)),
    ]
    last_block = at[f"b{n_blocks}_ff"] if later else at["b1_add2"]
    overview = (
        _p("A Vision Transformer (ViT) is the transformer from language models, fed with an image instead of a "
           "sentence. The four drawings above show the same model, from far away (A) to close up (C and D). Read each "
           "one from top to bottom; the small gray numbers are step numbers.")
        + "<ul>"
        f"<li><b>A · The whole ViT.</b> The image is cut into {N_PATCHES} patches, and every patch becomes a row of "
        f"{width} numbers, like a word (steps 1–{at['embed']}). Three learned rows join them, [CLS], [DET1] and "
        f"[DET2], and every row gets its position ({at['special']}–{at['position']}). {n_blocks} encoder blocks "
        f"update all {n} rows ({at['b1_norm1']}–{last_block}). Finally each kind of row goes to its own head "
        f"({at['final_norm']}–{st.count}).</li>"
        "<li><b>B · Inside an encoder block.</b> The same two halves as in a GPT block: <b>attention</b>, where the rows "
        "look at each other, then <b>feed-forward</b>, where each row works alone, each with <i>normalize</i> before "
        "and <i>⊕ add</i> after.</li>"
        f"<li><b>C · Inside attention.</b> Every head makes Q, K and V ({qkv}), compares every Q with every K ({sc}), "
        f"turns the scores into percentages ({sm}) and mixes the V vectors ({mx}). <b>There is no mask</b>: the whole "
        "image is there at once, so every row sees every row.</li>"
        f"<li><b>D · The three heads.</b> [CLS] → the image's class ({at['cls']}). [DET1] and [DET2] → one object each, "
        f"with a class or “no object”, and a box ({at['det_class']}–{at['det_box']}). The patch rows → the class of "
        f"every pixel, the mask ({at['seg']}).</li></ul>"
        + _p(f"<b>The table's size along the way:</b> image (8, 8) → patches {_shape(trace.patches.shape)} → "
             f"{_shape(trace.patch_vectors.shape)} → with the 3 extra rows <code>{size}</code> → stays "
             f"<code>{size}</code> through every block → class (3,), boxes ({N_DET}, 4), mask (8, 8).")
        + _p(f"This model is <b>trained</b>, so its answers are right: this image shows {shown}. See how it learned "
             'in <a href="vit_training.html">training</a>, and more images in <a href="vit_inference.html">'
             "inference</a>. Follow one row with the picker below the drawings: [CLS], a [DET] row, or any patch.")
        + _note("Press <b>Next</b> to start. At every step, the <b>blue boxes</b> show where you are in all four "
                "drawings, finished parts of drawing A turn green, and the Next button names the step that comes next. "
                "You can also click any box in a drawing to jump to its step.")
    )
    lead = ("Start with the overview, then press <b>Next ▶</b>. Drawing A is the whole model; B, C and D zoom into an "
            "encoder block, into attention and into the three heads. The blue boxes show where the current step "
            "happens.")
    return st.render(title=f"Step by step through a Vision Transformer: {shown}", lead=lead, groups=groups,
                     drawings=arch, overview_title="The whole Vision Transformer at a glance", overview=overview,
                     legend=_legend(width), follow=n, picker=_picker(st.name, trace.patches))


# Training, step by step

LOSS_LABELS = {"classification": "classification", "segmentation": "segmentation",
               "detection_class": "detection: classes", "detection_box": "detection: boxes", "total": "total"}
LOSS_COLORS = {"classification": "#0969da", "segmentation": "#1a7f37", "detection_class": "#bc4c00",
               "detection_box": "#8250df", "total": "#1f2328"}


def _smooth(values: Sequence[float], window: int) -> np.ndarray:
    """Moving average; the first points average what is there so far."""
    v = np.asarray(values, dtype=float)
    if len(v) <= window:
        return np.cumsum(v) / np.arange(1, len(v) + 1)
    start = np.cumsum(v[:window - 1]) / np.arange(1, window)
    return np.concatenate([start, np.convolve(v, np.ones(window) / window, mode="valid")])


def _loss_chart(history: Sequence[dict[str, float]], keys: Sequence[str], *, window: int = 25, width: int = 640,
                height: int = 250) -> str:
    """Loss curves on a log scale, each averaged over `window` steps."""
    left, right, top, bottom = 46, 150, 10, 34
    pw, ph = width - left - right, height - top - bottom
    lo, hi = -3, 1
    count = len(history)

    def x(i: float) -> float:
        return left + pw * i / max(count - 1, 1)

    def y(v: float) -> float:
        return top + ph * (hi - np.log10(max(v, 10.0 ** lo))) / (hi - lo)

    parts = []
    for e in range(lo, hi + 1):
        parts.append(f'<line x1="{left}" x2="{left + pw}" y1="{y(10.0 ** e):.1f}" y2="{y(10.0 ** e):.1f}" '
                     f'stroke="#eaeef2"/><text x="{left - 6}" y="{y(10.0 ** e) + 4:.1f}" text-anchor="end">'
                     f"{10.0 ** e:g}</text>")
    tick = 500 if count > 1000 else 100
    for i in range(0, count + 1, tick):
        parts.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{top + ph}" y2="{top + ph + 4}" stroke="#8c959f"/>'
                     f'<text x="{x(i):.1f}" y="{top + ph + 16}" text-anchor="middle">{i:,}</text>')
    for k, key in enumerate(keys):
        values = _smooth([h[key] for h in history], window)
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values) if i % 4 == 0 or i == count - 1)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{LOSS_COLORS[key]}" stroke-width="2"/>'
                     f'<line x1="{left + pw + 12}" x2="{left + pw + 30}" y1="{top + 12 + 18 * k}" '
                     f'y2="{top + 12 + 18 * k}" stroke="{LOSS_COLORS[key]}" stroke-width="3"/>'
                     f'<text x="{left + pw + 35}" y="{top + 16 + 18 * k}">{esc(LOSS_LABELS[key])}</text>')
    parts.append(f'<text x="{left + pw / 2:.0f}" y="{height - 4}" text-anchor="middle">training step</text>'
                 f'<text transform="translate(11 {top + ph / 2:.0f}) rotate(-90)" text-anchor="middle">'
                 "loss (log scale)</text>"
                 f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#8c959f"/>')
    return (f'<svg class="chart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" font-family="{_SANS}" font-size="11" fill="#1f2328">{"".join(parts)}</svg>')


def _gallery(model: TinyViT, examples: Sequence[Example], px: int = 13) -> str:
    """The model's answers for some images: mask colors and boxes; dashed gray = the right boxes."""
    items = []
    for example in examples:
        trace = model.forward(example.image)
        p = predict(trace)
        right = (p.label == example.label and (p.mask == example.mask).all() and len(p.detections) == len(example.boxes)
                 and all(any(d.label == example.box_labels[j] and box_iou(d.box, example.boxes[j]) >= 0.5
                             for d in p.detections) for j in range(len(example.boxes))))
        items.append(
            f'<figure><div class="flow" style="margin:0;gap:4px">{image_svg(example.image, px=px)}'
            f"{answers_svg(trace, px=px, truth=example)}</div>"
            f"<span><b>{esc(CLASSES[p.label])}</b> {p.probability:.0%} · {len(p.detections)} "
            f"{'box' if len(p.detections) == 1 else 'boxes'} · "
            f"{int((p.mask == example.mask).sum())}/64 pixels · {'all right ✓' if right else 'a mistake ✗'}"
            "</span></figure>"
        )
    return '<div class="gal">' + "".join(items) + "</div>"


def _truth_gallery(examples: Sequence[Example], px: int = 13) -> str:
    return '<div class="gal">' + "".join(
        f'<figure><div class="flow" style="margin:0;gap:4px">{image_svg(e.image, px=px)}{truth_svg(e, px=px)}</div>'
        f"<span>class <b>{esc(CLASSES[e.label])}</b> · {len(e.boxes)} {'box' if len(e.boxes) == 1 else 'boxes'}"
        "</span></figure>"
        for e in examples) + "</div>"


def _metrics_table(results: dict[str, float]) -> str:
    return _table(["task", "measure", "result"], [
        ["classification", "share of images with the right class", f"{results['accuracy']:.1%}"],
        ["segmentation", "share of pixels with the right class", f"{results['pixel_accuracy']:.1%}"],
        ["segmentation", "mean IoU over the 4 pixel classes", f"{results['mean_iou']:.2f}"],
        ["detection", "objects found: right class and IoU ≥ 0.5 (recall)", f"{results['recall']:.1%}"],
        ["detection", "boxes that are right (precision)", f"{results['precision']:.1%}"],
    ])


def _upper_share(model: TinyViT, examples: Sequence[Example]) -> float:
    """In images with two objects, how often [DET1] takes the upper object (or the left one, at equal height)."""
    upper = total = 0
    for example in examples:
        if len(example.boxes) != N_DET:
            continue
        rows = {r: j for r, j in match(model.forward(example.image), example)}
        first, second = example.boxes[rows[0]], example.boxes[rows[1]]
        upper += (first[1], first[0]) < (second[1], second[0])
        total += 1
    return upper / max(total, 1)


def _mean_looks(trace: ForwardTrace, row: int) -> np.ndarray:
    """Where one row looks in the last block, averaged over its heads."""
    return np.mean([head.weights[row] for head in trace.blocks[-1].attention.heads], axis=0)


def training_html(untrained: TinyViT, trained: TinyViT, history: Sequence[dict[str, float]],
                  train_set: Sequence[Example], test_set: Sequence[Example], example: Example, *,
                  learning_rate: float = 0.01, batch_size: int = 32) -> str:
    """How the weights are learned: one training step on `example` with the untrained weights, then the whole run."""
    trace = untrained.forward(example.image)
    losses = loss(trace, example)
    grads = backward(untrained, trace, losses)
    n, width = trace.hidden.shape
    size = _shape((n, width))
    steps = len(history)
    st = _Stepper()
    add, at = st.add, st.at
    loop = "A · the training loop"
    det_rows = list(TOKENS[1:FIRST_PATCH])
    objects = [f"object {j + 1}" for j in range(len(example.boxes))]

    add("data", "Data", (loop, "training images"), "The training data: images with the right answers",
        f"{len(train_set):,} images × 3 kinds of answers",
        _p(f"Training needs examples with the right answers. Ours are {len(train_set):,} random images of shapes, each "
           "with three answers: its <b>class</b> (for the [CLS] row), the class of every pixel, the <b>mask</b> (for "
           "the patch rows), and a <b>box</b> around every object (for the [DET] rows). Below: 6 of them, each "
           "image next to its answers.")
        + _truth_gallery(train_set[:6])
        + _p("Real datasets are made by people: ImageNet has 1.28 million photos labeled with 1 of 1,000 classes; COCO "
             "has 118,000 photos with a box and an outline for every object. Our answers are generated together with "
             "the images, so they are always right.", "hint")
        + _p(f"Each training step uses a <b>batch</b> of {batch_size} random images. The next steps follow one of "
             f"them through one training step, starting from <b>random</b> weights."),
        "train_set, test_set = datasets()")
    add("forward", "Forward", (loop, "forward pass"), "Forward pass: the untrained model's answers",
        "image → class, boxes, mask",
        _p("Exactly the forward pass of the <a href=\"vit_steps.html\">step-by-step page</a>, but the weights are "
           "still random, so the answers are nonsense. Training will measure how wrong they are and fix the weights.")
        + flow(fig("Input", image_svg(example.image, px=22)), op("forward"),
               fig("Answers (random weights)", answers_svg(trace, truth=example)),
               fig("Right answers", truth_svg(example)))
        + bars_html(trace.class_probabilities, CLASSES),
        "trace = model.forward(example.image)")
    p_right = float(trace.class_probabilities[example.label])
    add("loss_cls", "Loss: class", (loop, "losses", "classification"), "Loss ①: classification",
        f"p(right class) = {p_right:.1%} → loss {losses.classification:.3f}",
        _p(f"The right class is <b>{esc(CLASSES[example.label])}</b>. The [CLS] head gave it {p_right:.1%}. The loss is "
           "<b>−log p</b>, called <i>cross-entropy</i>: 0 when p = 100%, 0.69 at 50%, 2.3 at 10%. The less "
           "probability on the right answer, the bigger the loss.")
        + _table(["class", "probability", "right?"], [
            [_class_tag(c), _pbar(float(trace.class_probabilities[c])), "✓" if c == example.label else ""]
            for c in range(len(CLASSES))])
        + f'<div class="calc">loss = −log({p_right:.3f}) = <b>{losses.classification:.3f}</b></div>',
        "losses = loss(trace, example); losses.classification")
    rows, cols = np.indices(example.mask.shape)
    right_p = trace.seg_probabilities[rows, cols, example.mask]
    add("loss_seg", "Loss: pixels", (loop, "losses", "segmentation"), "Loss ②: segmentation, pixel by pixel",
        f"64 pixels → 64 losses → average {losses.segmentation:.3f}",
        _p("Every pixel is a small classification: background, square, plus or bar. Take the probability each pixel "
           "gave its right class, take −log of each, and average the 64 numbers.")
        + flow(fig("Right mask", truth_svg(example, px=20)),
               mat("p(right class), per pixel", right_p, None, None, kind="prob", cell=(30, 19), note="8 × 8 pixels"),
               op("−log", "each pixel"),
               mat("Loss per pixel", -np.log(right_p), None, None, cell=(30, 19), note="8 × 8 pixels"),
               op("average"), f'<div class="calc"><b>{losses.segmentation:.3f}</b></div>'),
        "losses.segmentation")
    costs = np.array([[-trace.det_probabilities[r, example.box_labels[j]]
                       + 5 * np.abs(trace.boxes[r] - example.boxes[j]).sum() for j in range(len(example.boxes))]
                      for r in range(N_DET)])
    options = []
    for rows_ in permutations(range(N_DET), len(example.boxes)):
        pairs = ", ".join(f"[{TOKENS[1 + r]}] ↔ {objects[j]}" for j, r in enumerate(rows_))
        total = sum(costs[r, j] for j, r in enumerate(rows_))
        chosen = sorted((r, j) for j, r in enumerate(rows_)) == sorted(losses.matches)
        options.append([pairs, f"{total:.2f}", "✓ the cheapest: used" if chosen else ""])
    target_rows = [[_tag(TOKENS[1 + r], DET_COLORS[r]), esc(DET_CLASSES[losses.det_targets[r]]),
                    f"{trace.det_probabilities[r, losses.det_targets[r]]:.1%}",
                    f"{-np.log(trace.det_probabilities[r, losses.det_targets[r]]):.3f}"] for r in range(N_DET)]
    add("loss_det", "Loss: objects", (loop, "losses", "detection"), "Loss ③: detection, after matching",
        f"match {N_DET} rows to {len(example.boxes)} objects → class loss {losses.detection_class:.3f} + box loss "
        f"{losses.detection_box:.3f}",
        _p("There is no fixed order between the [DET] rows and the objects. So first, <b>match</b> them: try every "
           "way to pair rows with objects, and keep the cheapest. The cost of a pair is −(the row's probability for "
           "the object's class) + 5 × (how far the boxes are apart, the sum of the 4 differences). This is "
           "<i>Hungarian matching</i>, as in DETR; with 2 rows we can simply try both orders.")
        + flow(fig("Rows' boxes now, and the right boxes (dashed)",
                   image_svg(example.image, px=22, boxes=[(b, TRUTH, objects[j]) for j, b in enumerate(example.boxes)]
                             + _det_boxes(trace, all_rows=True))),
               mat("Cost of each pair", costs, [f"[{t}]" for t in det_rows], objects, note="rows × objects",
                   cell=(56, 22)))
        + _table(["pairing", "total cost", ""], options)
        + _p("Then every [DET] row gets a class to learn: its matched object's class, or <b>no object</b> if it has no "
             "match. Its class loss is −log p, as in loss ①; the two are averaged. Each matched row also gets a <b>box "
             "loss</b>: 5 × the sum of |its box − the object's box|, averaged over the objects.")
        + _table(["row", "should say", "probability now", "−log p"], target_rows)
        + f'<div class="calc">detection loss = classes {losses.detection_class:.3f} + boxes '
          f"{losses.detection_box:.3f}; total loss = {losses.classification:.3f} + {losses.segmentation:.3f} + "
          f"{losses.detection_class:.3f} + {losses.detection_box:.3f} = <b>{losses.total:.3f}</b></div>",
        "match(trace, example); losses.detection_class, losses.detection_box")
    seg_right = losses.d_seg_logits[rows, cols, example.mask]
    add("d_heads", "Backward: heads", (loop, "backward pass", "B · the three heads"),
        "Backward ①: the gradient at each head's scores",
        "losses → gradients at (3,), (2, 4), (2, 4), (8, 8, 4)",
        _p("The backward pass starts where the losses were made. The <b>gradient</b> of a number says how much the "
           "total loss would change if that number grew a little. For softmax with cross-entropy, it is simply "
           "<b>guess − answer</b>: the probabilities minus 1 at the right answer, divided by how many terms were "
           "averaged. For the boxes it is ±5 per coordinate, times the sigmoid's slope.")
        + flow(mat("At the class scores", losses.d_class_logits[None], ["CLS"], list(CLASSES), note="p − right"),
               mat("At the [DET] class scores", losses.d_det_logits, det_rows, list(DET_CLASSES),
                   note="(p − right) ÷ 2"),
               mat("At the box scores", losses.d_box_logits, det_rows, ["x", "y", "w", "h"], note="matched rows only"))
        + flow(mat("At the pixel scores, each pixel's right class", seg_right, None, None, cell=(34, 19),
                   note="(p − 1) ÷ 64: negative = raise this score")),
        "losses.d_class_logits, losses.d_det_logits, losses.d_box_logits, losses.d_seg_logits")
    add("d_meet", "Backward: meet", (loop, "backward pass", "B · normalize, split the rows"),
        "Backward ②: the three heads' gradients meet in the final rows", f"→ gradient {size}",
        _p("Each head sends its gradient back through its own weights to <b>its own rows</b> of the final table: row 0 "
           "from the class head, rows 1–2 from the detection head, rows 3–18 from the segmentation head. Below this "
           "point there is one shared encoder, so from here on the three tasks' gradients are <b>added together</b> "
           "in every weight.")
        + flow(mat("Gradient at the final rows", grads.hidden, TOKENS, cell=SMALL,
                   note="row 0: class · rows 1–2: detection · rows 3–18: segmentation"),
               op("back through", "the final normalize"),
               mat("Gradient at block 2's output", grads.block_outputs[-1], TOKENS, cell=SMALL)),
        "grads = backward(model, trace, losses); grads.hidden")
    param_rows = [[f"<code>{esc(name)}</code>", _shape(g.shape), f"{g.size:,}", f"{np.abs(g).max():.4f}"]
                  for name, g in grads.weights.items()]
    total_weights = sum(g.size for g in grads.weights.values())
    add("d_encoder", "Backward: encoder", (loop, "backward pass", "B · blocks 2 and 1, embeddings"),
        "Backward ③: through both blocks, down to the patch embedding",
        f"→ a gradient for each of the {total_weights:,} weights",
        _p("The gradient flows back through block 2 and block 1 in reverse order, exactly as in a language model: "
           "feed-forward, normalize, attention with its heads, normalize, and the shortcuts pass it straight through. "
           "At the bottom it reaches the rows' starting values: the gradient of the position table is the gradient at "
           "x itself, [CLS] and the [DET] rows take theirs, and every patch row sends its gradient through W_patch.")
        + flow(mat("Gradient at block 1's output", grads.block_outputs[0], TOKENS, cell=SMALL),
               op("blocks", "in reverse"), mat("Gradient at x", grads.embeddings, TOKENS, cell=SMALL),
               op("→"), mat("W_patch's gradient", grads.weights["w_patch"], PIXEL_COLS, cell=SMALL))
        + _table(["weight table", "shape", "weights", "largest gradient"], param_rows),
        "grads.weights['w_patch']   # one gradient table per weight table")
    w_before = untrained.w_class
    g_class = grads.weights["w_class"]
    w_after = w_before - learning_rate * g_class / (np.abs(g_class) + 1e-8)
    add("update", "Update", (loop, "Adam update"), "Update: every weight takes a small step downhill (Adam)",
        f"all {total_weights:,} weights change",
        _p("Plain gradient descent would subtract learning rate × gradient. ViTs are trained with <b>Adam</b>, which "
           "keeps two running averages per weight: of its gradient (which way to go) and of its squared gradient "
           "(how big its gradients usually are), and steps by their ratio. So every weight moves at a similar pace, "
           "whatever the size of its gradient.")
        + _p(f"In the very first step that ratio is just the gradient's <b>sign</b>: every weight moves by exactly "
             f"{learning_rate:g}, against its gradient. Here is W_class with this image's gradient (training uses the "
             f"average gradient of {batch_size} images):")
        + flow(mat("W_class before", w_before, None, list(CLASSES), cell=SMALL), op("−"),
               mat("its gradient", g_class, None, list(CLASSES), cell=SMALL), op("Adam, step 1", f"× {learning_rate:g}"),
               mat("W_class after", w_after, None, list(CLASSES), cell=SMALL))
        + _p(f"The learning rate starts at {learning_rate:g} and shrinks to 0 along a cosine curve, so the last steps "
             "are tiny and the weights settle.", "hint"),
        "train(model, train_set)   # Adam with a cosine learning rate, inside")
    first = history[0]
    loss_rows = [[esc(LOSS_LABELS[k]), f"{first[k]:.3f}", f"{np.mean([h[k] for h in history[-100:]]):.3f}"]
                 for k in LOSS_LABELS]
    add("loop", "Repeat", (loop, "repeat"), f"Repeat {steps:,} times",
        f"loss {first['total']:.2f} → {np.mean([h['total'] for h in history[-100:]]):.2f}",
        _p(f"Forward, losses, backward, update: {steps:,} times, each time with a new random batch of {batch_size} "
           f"images. That is {steps * batch_size:,} images in all, so every training image is seen about "
           f"{steps * batch_size / len(train_set):.0f} times (<i>epochs</i>). The curves are averaged over 25 steps; "
           "the scale is logarithmic, so every line is 10 times the one below.")
        + _loss_chart(history, [k for k in LOSS_LABELS if k != "total"])
        + _table(["loss", "first step", "last 100 steps"], loss_rows)
        + _p("The pixel and class losses fall fastest. The boxes are the slowest, as in real detection transformers, "
             "which train for much longer than classifiers.", "hint"),
        f"history = train(model, train_set, steps={steps})")
    results = evaluate(trained, list(test_set))
    trained_trace = trained.forward(example.image)
    add("results", "Results", (loop, "after training", "test images"), "What it learned: answers for new images",
        f"{len(test_set)} test images the model never trained on",
        _p(f"The real test: <b>{len(test_set)} new images</b> the model never saw in training. Here is the image we "
           "followed, now with the trained weights, then 6 test images. Each picture pair is the input and the "
           "answers: mask colors and boxes, with the right boxes dashed.")
        + flow(fig("Input", image_svg(example.image, px=22)), op("trained model"),
               fig("Answers after training", answers_svg(trained_trace, truth=example)))
        + _gallery(trained, test_set[:6])
        + _metrics_table(results),
        "evaluate(model, test_set)")
    upper = _upper_share(trained, test_set)
    add("attention", "Attention", (loop, "after training", "where the rows look"),
        "What it learned: where [CLS], [DET1] and [DET2] look",
        "block 2's attention, before → after training",
        _p("Nobody told the rows where to look; training shaped their attention because it lowered the losses. Below: "
           "where each special row looks in block 2 (the average of its heads), before and after training.")
        + "".join(
            f"<h4>[{TOKENS[r]}]</h4>"
            + flow(looks_fig(example.image, _mean_looks(trace, r), "before training"), op("training"),
                   looks_fig(example.image, _mean_looks(trained_trace, r), "after training"))
            for r in range(FIRST_PATCH))
        + _p(f"The two [DET] rows have split the work: in {upper:.0%} of the test images with two objects, [DET1] "
             "takes the upper one (or the left one) and [DET2] the other. DETR's object queries specialize in the same "
             "way, by region and size."),
        "trained.forward(image).blocks[-1].attention.heads[h].weights[0]   # [CLS]'s row")
    add("compare", "Train vs use", (loop, "training vs inference"), "Training vs inference",
        "the same forward pass, used two ways",
        _table(["", "Training", "Inference"], [
            ["Input", f"batches of {batch_size} images, with their right answers", "one new image, no answers"],
            ["Forward pass", "the same", "the same"],
            ["Afterwards", "3 losses → backward pass → Adam update", "read the answers: argmax, drop “no object”"],
            ["Weights", "change every step", "fixed"],
            ["Matching", "pairs [DET] rows with objects for the loss", "not needed: each row reports what it found"],
            ["Loop / cache", "no", "no: one pass, nothing to cache"],
        ])
        + _p("<b>Compared with training a language model:</b> there, the text is its own answer key (the next word), "
             "and every position is one question. A ViT needs answers made by people (classes, masks, boxes), and the "
             "detection rows need matching first. The backward pass and the update are the same.")
        + _p('See the trained model on more new images in <a href="vit_inference.html">inference</a>.'),
        "trained.forward(image)   # inference: forward only")

    box = st.box
    loss_steps = [at["loss_cls"], at["loss_seg"], at["loss_det"]]
    back = [at["d_heads"], at["d_meet"], at["d_encoder"]]
    update = [at["update"]]
    drawing_a = (
        f'<div class="az"><h5><i class="zl">A</i>The training loop</h5><div class="sub">top to bottom, then around '
        f'again</div><div class="pill">{len(train_set):,} training images</div>{_dn()}'
        + box(f"A batch of {batch_size} images", [at["data"]], done=True) + _dn()
        + box("Forward pass", [at["forward"]], zoom="B", done=True) + _dn("class, boxes, mask")
        + box("Three losses", loss_steps, done=True) + _dn("one number")
        + box("Backward pass", back, zoom="B", done=True) + _dn("a gradient per weight")
        + box("Adam: update every weight", update, done=True) + _dn()
        + box(f"↺ Repeat {steps:,} times", [at["loop"]], done=True)
        + '<div class="pill">after training</div>'
        + box("New images: results", [at["results"]], done=True) + '<div class="gap"></div>'
        + box("Where the rows look", [at["attention"]], done=True) + '<div class="gap"></div>'
        + box("Training vs inference", [at["compare"]], done=True)
        + "</div>"
    )
    def fb(name: str, back_step: int, **options) -> str:
        """A box used in the forward step and, in reverse, in one backward step."""
        return box(name, [at["forward"], back_step], back=[back_step], target=at["forward"], **options)

    drawing_b = (
        '<div class="az heads"><h5><i class="zl">B</i>Forward ↓, backward ↑</h5>'
        '<div class="sub">Forward: top to bottom (blue). Backward: the same boxes, bottom to top (orange). Update: '
        "every box with weights (green).</div><div class=\"tgrid\">"
        f'<div class="pill">image (8, 8)</div>{_dn()}'
        + fb("Patches, × W_patch, + rows, + position", at["d_encoder"], green=update) + _dn(size)
        + fb("Encoder block 1", at["d_encoder"], green=update) + _dn(size)
        + fb("Encoder block 2", at["d_encoder"], green=update) + _dn(size)
        + fb("Normalize, split the rows", at["d_meet"]) + _dn()
        + '<div class="lanes3 tight">'
        + _lane(CLASS_COLORS["square"], "[CLS]", fb("Class head", at["d_heads"], green=update, numbers=False))
        + _lane(DET_COLORS[0], "[DET]", fb("Box head", at["d_heads"], green=update, numbers=False))
        + _lane(CLASS_COLORS["bar"], "patches", fb("Mask head", at["d_heads"], green=update, numbers=False))
        + f"</div>{_dn('vs. the right answers')}"
        + box("Losses: class + pixels + objects", [*loss_steps, at["d_heads"]], back=[at["d_heads"]])
        + '<div class="brail" style="grid-row:2 / 16" title="the gradients flow back up"></div>'
        "</div></div>"
    )
    arch = f'<div class="arch">{drawing_a}{drawing_b}</div>'
    groups: list[tuple[str, Iterable[int]]] = [
        ("start", [0]),
        ("one training step", range(at["data"], at["update"] + 1)),
        ("repeat", [at["loop"]]),
        ("results", range(at["results"], at["compare"] + 1)),
    ]
    overview = (
        _p("A ViT learns like any neural network: guess, measure how wrong the guess is, find out which way every "
           "weight should move, move it a little, repeat. What is special here is that <b>one encoder learns three "
           "jobs at once</b>, and that detection needs a matching step before it can be scored.")
        + "<ul>"
        f"<li><b>A · The training loop.</b> Take a batch of images with their answers ({at['data']}), run the forward "
        f"pass ({at['forward']}), compute three losses ({at['loss_cls']}–{at['loss_det']}), run the backward pass "
        f"({at['d_heads']}–{at['d_encoder']}), update every weight with Adam ({at['update']}), and repeat "
        f"{steps:,} times ({at['loop']}). Then check new images ({at['results']}–{at['compare']}).</li>"
        "<li><b>B · Forward ↓, backward ↑.</b> The forward pass goes down through the same boxes as on the "
        '<a href="vit_steps.html">step-by-step page</a>. The backward pass goes up through them in reverse '
        "(orange): the three heads' gradients start separately and meet in the shared encoder.</li></ul>"
        + _note("Press <b>Next</b> to start. Blue = forward; orange = backward; green = weights being updated. You can "
                "also click any box in the drawings to jump to its step.")
    )
    lead = ("How the Vision Transformer's weights are learned: forward pass, three losses, backward pass, update, "
            "repeat. Start with the overview, then press <b>Next ▶</b>.")
    legend = (
        '<div class="legend"><span>Drawings:</span>'
        '<span><span class="sw" style="background:#0969da"></span>forward / current step</span>'
        '<span><span class="sw" style="background:#bc4c00"></span>backward: gradients</span>'
        '<span><span class="sw" style="background:#dafbe1;border-color:#4ac26b"></span>done or updated</span>'
        '<span>· Tables:</span><span><span class="sw" style="background:#b2182b"></span>positive</span>'
        '<span><span class="sw" style="background:#2166ac"></span>negative</span>'
        '<span><span class="sw" style="background:#08306b"></span>high percentage</span>'
        f'<span>· Pictures:</span><span><span class="sw" style="border:2px dashed {TRUTH}"></span>right box</span>'
        + "".join(f'<span><span class="sw" style="background:{CLASS_COLORS[c]}"></span>{c}</span>' for c in CLASSES)
        + "</div>"
    )
    return st.render(title=f"Training a Vision Transformer, step by step: {_count(len(example.boxes), CLASSES[example.label])}",
                     lead=lead, groups=groups, drawings=arch, overview_title="Training at a glance", overview=overview,
                     legend=legend)


# Inference, step by step


def inference_html(model: TinyViT, test_set: Sequence[Example], example: Example, single: Example) -> str:
    """Using the trained model on new images: one forward pass, then three readouts."""
    trace = model.forward(example.image)
    prediction = predict(trace)
    n, width = trace.hidden.shape
    st = _Stepper()
    add, at = st.add, st.at
    use = "A · one image in, three answers out"
    shown = _count(len(example.boxes), CLASSES[example.label])

    add("forward", "One pass", (use, "one forward pass"), "A new image goes through the model once",
        f"(8, 8) → ({n}, {width}) → the heads",
        _p(f"This test image shows {shown}; the model never saw it in training. It goes through exactly the 26 steps "
           'of the <a href="vit_steps.html">step-by-step page</a>: patches, rows, 2 encoder blocks, normalize. That '
           "is the whole computation: <b>one pass</b>.")
        + _note("<b>No loop, no KV cache.</b> A language model writes one word per pass, so it keeps every word's keys "
                "and values in a KV cache to avoid recomputing them. A ViT gets the whole image at once and answers "
                "in a single pass, so there is nothing to reuse. (Video models and image <i>generators</i> are "
                "different stories.)")
        + flow(fig("New image", image_svg(example.image, px=24)), op("forward", "steps 1–21"),
               mat("Final rows", trace.hidden, TOKENS, cell=SMALL), op("heads")),
        "trace = model.forward(image)")
    add("class", "Class", (use, "[CLS] → class"), "Classification: take the most likely class",
        f"(3,) probabilities → {CLASSES[prediction.label]}",
        _p(f"The [CLS] head gives 3 probabilities; the answer is the largest: <b>{esc(CLASSES[prediction.label])}</b> "
           f"({prediction.probability:.1%}). Real classifiers report the top answer, or the top 5.")
        + bars_html(trace.class_probabilities, CLASSES),
        "CLASSES[trace.class_probabilities.argmax()]")
    confidence = trace.seg_probabilities.max(axis=-1)
    add("mask", "Mask", (use, "patch rows → mask"), "Segmentation: the most likely class of every pixel",
        "(8, 8, 4) probabilities → mask (8, 8)",
        _p("Every pixel takes its most likely class. The middle table shows how sure the model is about each pixel: "
           "it is least sure at the edges of shapes and patches.")
        + flow(fig("New image", image_svg(example.image, px=22)), op("patch rows"),
               mat("Confidence: the top probability", confidence, None, None, kind="prob", cell=(30, 19),
                   note="8 × 8 pixels"),
               op("most likely class"), fig("Mask", image_svg(example.image, px=22, mask=prediction.mask, grid=False)))
        + _p("Real ViT segmenters predict per 16×16 patch and enlarge the result to the photo's size (upsampling), "
             "then often smooth it.", "hint"),
        "trace.seg_probabilities.argmax(axis=-1)")
    det_table = [[_tag(TOKENS[1 + r], DET_COLORS[r]), _pbar(float(trace.det_probabilities[r].max())),
                  esc(DET_CLASSES[int(trace.det_probabilities[r].argmax())]),
                  "kept" if int(trace.det_probabilities[r].argmax()) != NO_OBJECT else "dropped"] for r in range(N_DET)]
    add("boxes", "Boxes", (use, "[DET] rows → boxes"), "Detection: keep the [DET] rows that found an object",
        f"{N_DET} rows → {len(prediction.detections)} boxes",
        _p("Each [DET] row reports a class and a box. Rows whose most likely class is “no object” are dropped; the "
           f"others are the detections. Times {IMAGE_SIZE} turns the box numbers into pixels.")
        + _table(["row", "top probability", "class", ""], det_table)
        + flow(fig("Detections", image_svg(example.image, px=24, boxes=_det_boxes(trace))),
               fig("Right boxes (dashed)", truth_svg(example, px=24)))
        + _note("<b>No duplicate removal needed.</b> Classic detectors propose thousands of overlapping boxes and "
                "remove the duplicates afterwards (non-maximum suppression). Matching during training taught each "
                "object to exactly one [DET] row, so DETR-style detectors skip that step."),
        "predict(trace).detections")
    one = model.forward(single.image)
    one_rows = [[_tag(TOKENS[1 + r], DET_COLORS[r])] + [_pbar(float(one.det_probabilities[r, c]))
                                                         for c in range(len(DET_CLASSES))] for r in range(N_DET)]
    add("one_object", "One object", (use, "[DET] rows → boxes"), "Only one object: one row says “no object”",
        f"{N_DET} rows → {len(predict(one).detections)} box",
        _p(f"This image has a single {esc(CLASSES[single.label])}. There are still {N_DET} [DET] rows; one of them "
           "finds it and the other answers <b>no object</b>. That is why the extra class exists: the number of "
           f"objects is not fixed, the number of rows is. Real DETR models use 100 rows for up to 100 objects.")
        + _table(["row", *(esc(c) for c in DET_CLASSES)], one_rows)
        + flow(fig("Detections", image_svg(single.image, px=24, boxes=_det_boxes(one))),
               fig("Mask", image_svg(single.image, px=24, mask=predict(one).mask, grid=False))),
        "predict(model.forward(image)).detections")
    add("gallery", "More images", (use, "more test images"), "More new images, not hand-picked",
        "the first 12 test images",
        _p("The first 12 test images, in order. Each pair: the input, then the answers (mask colors, the kept boxes; "
           "dashed = right boxes).")
        + _gallery(model, test_set[:12]),
        "[predict(model.forward(e.image)) for e in test_set[:12]]")
    results = evaluate(model, list(test_set))
    add("metrics", "How good?", (use, "how good?"), f"How good is it? All {len(test_set)} test images",
        "answers → scores",
        _metrics_table(results)
        + "<ul><li><b>IoU</b> (intersection over union) compares two areas: the overlap divided by the area covered by "
          "either; 1 = identical, 0 = no overlap. A box counts as found when its IoU with the right box is at least "
          "0.5.</li>"
          "<li>Real benchmarks use the same ideas: top-1 accuracy on ImageNet, mean IoU on ADE20K, and average "
          "precision (AP) on COCO, which also averages over many IoU thresholds.</li></ul>",
        "evaluate(model, test_set)")
    add("real", "Real ViTs", (use, "real models"), "From this toy to real Vision Transformers",
        "same recipe, bigger tables",
        _table(["", "This toy", "ViT-Base/16 (classification)", "DETR / YOLOS (detection)", "SETR, Segmenter (segmentation)"], [
            ["Image", "8×8, gray", "224×224, color", "about 800×1,200, color", "512×512, color"],
            ["Patches", "16 of 2×2", "196 of 16×16", "YOLOS: thousands of 16×16; DETR: a CNN's feature map",
             "1,024 of 16×16"],
            ["Numbers per row", str(width), "768", "256 (DETR) to 768 (YOLOS-B)", "768 to 1,024"],
            ["Heads × blocks", f"{len(trace.blocks[0].attention.heads)} × {len(trace.blocks)}", "12 × 12",
             "8 × 6 + 6 (DETR)", "12–16 × 12–24"],
            ["Extra rows", "[CLS], [DET1], [DET2]", "[CLS]", "100 object queries", "none (or one per class)"],
            ["Readout", "3 heads", "[CLS] → 1,000 classes", "class + box per query", "per patch → upsampled"],
        ])
        + _p("Same recipe everywhere: cut the image into patches, turn them into rows, let attention mix the rows, read "
             "the answer from the right rows."),
        "TinyViT()   # see README.md for the papers")

    box = st.box
    drawing_a = (
        '<div class="az heads"><h5><i class="zl">A</i>One image in, three answers out</h5>'
        f'<div class="sub">top to bottom</div><div class="pill">new image (8, 8)</div>{_dn()}'
        + box("One forward pass", [at["forward"]], done=True) + _dn(f"final rows ({n}, {width})")
        + '<div class="lanes3 tight">'
        + _lane(CLASS_COLORS["square"], "[CLS]", box("Most likely class", [at["class"]], done=True))
        + _lane(CLASS_COLORS["bar"], "patch rows", box("Most likely class per pixel", [at["mask"]], done=True))
        + _lane(DET_COLORS[0], "[DET] rows", box("Drop “no object”", [at["boxes"], at["one_object"]], done=True))
        + f"</div>{_dn('class, mask, boxes')}"
        + box("More new images", [at["gallery"]], done=True) + _dn()
        + box("How good is it?", [at["metrics"]], done=True) + _dn()
        + box("Real ViTs", [at["real"]], done=True)
        + "</div>"
    )
    drawing_b = (
        '<div class="az wide"><h5><i class="zl">B</i>Why no loop?</h5>'
        '<div class="sub">A language model writes; a ViT reads.</div><div class="lanes3 tight">'
        + _lane("#57606a", "GPT: write text",
                '<div class="pill">prefill the prompt</div>' + _dn() + '<div class="pill">decode 1 word</div>' + _dn()
                + '<div class="pill">decode 1 word</div>' + _dn("… until the end") + '<div class="pill">KV cache '
                "grows every step</div>")
        + _lane("#0969da", "ViT: read an image",
                box("One pass: all rows", [at["forward"]]) + _dn() + box("Three heads", [at["class"], at["mask"],
                                                                                         at["boxes"]])
                + _dn() + '<div class="pill">done: no cache</div>')
        + "</div></div>"
    )
    arch = f'<div class="arch">{drawing_a}{drawing_b}</div>'
    groups: list[tuple[str, Iterable[int]]] = [
        ("start", [0]), ("one image", range(at["forward"], at["one_object"] + 1)),
        ("many images", range(at["gallery"], st.count + 1)),
    ]
    overview = (
        _p("Inference = using the trained model on images it has never seen. For a ViT that is short: <b>one forward "
           "pass</b>, then each head's output is turned into an answer.")
        + "<ul>"
        f"<li><b>A · One image in, three answers out.</b> The forward pass ({at['forward']}), then the class "
        f"({at['class']}), the mask ({at['mask']}) and the boxes ({at['boxes']}–{at['one_object']}). Then many test "
        f"images ({at['gallery']}–{at['metrics']}) and how real models compare ({at['real']}).</li>"
        "<li><b>B · Why no loop?</b> A language model writes one word per pass and needs a KV cache; a ViT reads the "
        "whole image in one pass.</li></ul>"
        + _note("Press <b>Next</b> to start, or click any box in the drawings.")
    )
    lead = "Using the trained Vision Transformer on new images. Start with the overview, then press <b>Next ▶</b>."
    legend = (
        '<div class="legend"><span>Pictures:</span>'
        + "".join(f'<span><span class="sw" style="background:{CLASS_COLORS[c]}"></span>{c}</span>' for c in CLASSES)
        + f'<span><span class="sw" style="border:2px solid {DET_COLORS[0]}"></span>[DET1]\'s box</span>'
        f'<span><span class="sw" style="border:2px solid {DET_COLORS[1]}"></span>[DET2]\'s box</span>'
        f'<span><span class="sw" style="border:2px dashed {TRUTH}"></span>right box</span>'
        '<span>· Tables:</span><span><span class="sw" style="background:#08306b"></span>high percentage</span></div>'
    )
    return st.render(title=f"Inference with a Vision Transformer: {shown}", lead=lead, groups=groups, drawings=arch,
                     overview_title="Inference at a glance", overview=overview, legend=legend)


# Notebooks and files


def show_steps(model: TinyViT, example: Example, *, save_to: str | Path | None = None) -> None:
    """Show the forward-pass page in a notebook; optionally also save it as a standalone .html page."""
    fragment = steps_html(model, example)
    if save_to is not None:
        save_page(fragment, save_to, "Vision Transformer, step by step")
    _display(fragment)


def show_image(example: Example, trace: ForwardTrace | None = None, px: int = 24) -> None:
    """An image, its right answers and, given a forward pass, the model's answers."""
    items = [fig("Image", image_svg(example.image, px=px, labels=True)), fig("Right answers", truth_svg(example, px=px))]
    if trace is not None:
        items.append(fig("Model's answers", answers_svg(trace, px=px, truth=example)))
    _display(card('<div class="flow">' + "".join(items) + "</div>"))


def show_looks(trace: ForwardTrace, row: int = 0) -> None:
    """Where one row looks, in every head of every block."""
    body = "".join(
        f"<h4>Block {b + 1}</h4>" + '<div class="flow">' + "".join(
            looks_fig(trace.image, head.weights[row], f"Head {h}") for h, head in enumerate(block.attention.heads))
        + "</div>" for b, block in enumerate(trace.blocks))
    _display(card(body, f"Where {TOKENS[row]} looks"))


def _first(examples: Sequence[Example], label: int, n_objects: int, model: TinyViT | None = None) -> Example:
    """The first example with this class and number of objects; with a model, the first one it gets all right."""
    for example in examples:
        if example.label != label or len(example.boxes) != n_objects:
            continue
        if model is None:
            return example
        p = predict(model.forward(example.image))
        if (p.label == example.label and (p.mask == example.mask).all() and len(p.detections) == n_objects
                and all(any(d.label == example.box_labels[j] and box_iou(d.box, example.boxes[j]) >= 0.5
                            for d in p.detections) for j in range(n_objects))):
            return example
    return next(e for e in examples if e.label == label)


def build_pages(folder: str | Path = ".", *, steps: int = 2500) -> list[Path]:
    """Train the model (about a minute) and write the three pages."""
    folder = Path(folder)
    train_set, test_set = datasets()
    untrained = TinyViT()
    trained = copy.deepcopy(untrained)
    history = train(trained, train_set, steps=steps)
    plus, square, bar = (CLASSES.index(c) for c in ("plus", "square", "bar"))
    pages = [
        ("vit_steps.html", "Vision Transformer, step by step",
         steps_html(trained, _first(test_set, plus, 2, trained))),
        ("vit_training.html", "Training a Vision Transformer, step by step",
         training_html(untrained, trained, history, train_set, test_set, _first(train_set, bar, 2))),
        ("vit_inference.html", "Inference with a Vision Transformer",
         inference_html(trained, test_set, _first(test_set, square, 2, trained), _first(test_set, bar, 1, trained))),
    ]
    return [save_page(fragment, folder / name, title) for name, title, fragment in pages]


if __name__ == "__main__":
    for page in build_pages():
        print(f"Wrote {page}")
