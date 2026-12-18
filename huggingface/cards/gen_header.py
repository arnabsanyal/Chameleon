"""Header image for the Hugging Face cards: the Chameleon logo beside the paper title, with all text outlined to
paths (no font needed to view it), in the layout of the LazyWeights cards.

  curl -sLo /tmp/chameleon-logo.svg https://arnabsanyal.com/iclr2027/images/brand/chameleon-logo.svg
  python huggingface/cards/gen_header.py /tmp/chameleon-logo.svg      (needs fontTools and the DejaVu / Noto fonts)

Writes huggingface/cards/chameleon-header.svg, which stage_model_repo.py copies into every model repo.
"""
import os
import re
import sys

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chameleon-header.svg")
FONTS = {
    "serif-italic": "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf",
    "sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
}
TITLE, SUB = "#111827", "#4B5563"
_fonts = {}


def text_path(s, font, size, x, y):
    """Outline s with its baseline starting at (x, y); returns (path d, advance width)."""
    f = _fonts.setdefault(font, TTFont(FONTS[font]))
    gs, cmap, hmtx = f.getGlyphSet(), f.getBestCmap(), f["hmtx"]
    k = size / f["head"].unitsPerEm
    pen = SVGPathPen(gs, ntos=lambda v: ("%.2f" % v).rstrip("0").rstrip("."))
    cx = x
    for c in s:
        n = cmap[ord(c)]
        gs[n].draw(TransformPen(pen, (k, 0, 0, -k, cx, y)))
        cx += hmtx[n][0] * k
    return pen.getCommands(), cx - x


def main():
    logo = open(sys.argv[1]).read()
    m = re.fullmatch(r'\s*<svg[^>]*viewBox="0 0 512 512"[^>]*>(.*)</svg>\s*', logo, re.S)
    assert m, "expected the 512x512 Chameleon logo"
    inner = m.group(1)
    assert not re.search(r"<script|\son\w+=|href=", inner, re.I), "the logo should be plain shapes"
    # The logo's disc (r = 250 around the centre) becomes a disc of r = 90 centred at (100, 100).
    body = ['<g transform="translate(100 100) scale(0.36) translate(-256 -256)">%s</g>' % inner]
    d, _ = text_path("Chameleon", "serif-italic", 62, 222, 98)
    body.append('<path d="%s" fill="%s"/>' % (d, TITLE))
    for i, line in enumerate(("Dynamic Format Adapter", "for Efficient Diffusion")):
        d, w = text_path(line, "sans", 18, 226, 136 + i * 25)
        assert 226 + w < 652, (line, w)
        body.append('<path d="%s" fill="%s"/>' % (d, SUB))
    desc = "Chameleon logo beside the paper title, Chameleon: Dynamic Format Adapter for Efficient Diffusion."
    with open(OUT, "w") as f:
        f.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 200" width="660" height="200" role="img" '
                'aria-labelledby="t d"><title id="t">Chameleon</title><desc id="d">%s</desc>%s</svg>\n'
                % (desc, "".join(body)))
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
