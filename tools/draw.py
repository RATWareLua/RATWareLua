"""Vector parts of the page: lettering, tapes, card drawings. vhs.py films them."""
import random
from pathlib import Path
import cv2
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
INK, PAPER, RED = "#181818", "#b9b9b9", "#d0021b"
random.seed(20)

CARDS = [
    ("PukeyHub", "C++", ["Companion menu for", "PUKEY GODDESS SHOT TRICK"]),
    ("Lepidoptera-Executor", "C#", ["Executor for WuWa"]),
    ("MYBLib", "C", ["N-body motion and orbits,", "reproducible to the bit"]),
    ("Vivian", "C", ["Stores data as a", "living genome"]),
    ("SoSHub", "C++", ["Companion menu for", "Shards Of Solitude"]),
    ("ESPlib", "LUAU", ["ESP library for Roblox"]),
]


def poly(pts):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + "Z"


class Outline(BasePen):
    """Flattens curves and drops points too fine to see: the typewriter font is very detailed."""

    def __init__(self, glyphs, eps):
        super().__init__(glyphs)
        self.d, self.eps = "", eps

    def _moveTo(self, p):
        self.pts = [p]

    def _lineTo(self, p):
        self.pts.append(p)

    def _curveToOne(self, a, b, c):
        p = self.pts[-1]
        for t in (.25, .5, .75, 1):
            u = 1 - t
            self.pts.append(tuple(u**3 * p[i] + 3 * u * u * t * a[i] + 3 * u * t * t * b[i] + t**3 * c[i] for i in (0, 1)))

    def _closePath(self):
        c = cv2.approxPolyDP(np.array(self.pts, np.float32), self.eps, True)[:, 0]
        if len(c) > 2:
            self.d += poly(c)


class Face:
    def __init__(self, file):
        self.f = TTFont(HERE / file)
        self.gs, self.cmap = self.f.getGlyphSet(), self.f.getBestCmap()
        self.em = self.f["head"].unitsPerEm

    def width(self, s, size, track=0):
        return sum(self.gs[self.cmap[ord(c)]].width * size / self.em + track for c in s) - track

    def glyphs(self, s, x, y, size, track=0, jitter=0.0, eps=.14):
        k, out = size / self.em, []
        for c in s:
            g = self.gs[self.cmap[ord(c)]]
            pen = Outline(self.gs, eps)
            g.draw(TransformPen(pen, (k, 0, 0, -k, x, y + random.uniform(-jitter, jitter))))
            out.append(pen.d)
            x += g.width * k + track
        return out

    def path(self, *a, **kw):
        return "".join(self.glyphs(*a, **kw))


TYPE, TAPE, WALL = (Face(f) for f in ("SpecialElite-Regular.ttf", "BarlowSemiCondensed-SemiBold.ttf", "Tinos-Bold.ttf"))


def svg(w, h, body, css=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}"><style>{css}</style>{body}</svg>'


def rect(x, y, w, h, fill, extra=""):
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{fill}" {extra}/>'


def path(d, fill, extra=""):
    return f'<path fill="{fill}" d="{d}" {extra}/>'


def line(d, stroke, width, extra=""):
    return f'<path fill="none" stroke="{stroke}" stroke-width="{width}" d="{d}" {extra}/>'


def at(x, y, scale, inner, extra=""):
    return f'<g transform="translate({x:.1f} {y:.1f}) scale({scale:g})" {extra}>{inner}</g>'


def dots(n, w, h, fill):
    d = ""
    for _ in range(n):
        r = random.choice((1, 1, 1, 1.5, 2))
        d += f"M{random.uniform(0, w):.0f} {random.uniform(0, h):.0f}h{r}v{r}h-{r}z"
    return path(d, fill)


def cross(x, y, r):
    a, b, c, d = (random.uniform(-1.5, 1.5) for _ in range(4))
    return f"M{x + a:.1f} {y - r:.1f}L{x + b:.1f} {y + r:.1f}M{x - r:.1f} {y + c:.1f}L{x + r:.1f} {y + d:.1f}"


ROW = "YOU WILL NEVER BE ALONE. YOU WILL NEVER BE WITHOUT PURPOSE. "
def wall(w, h, size, lead):
    """The text wall from sequence_05. One outlined line, reused for every row."""
    step = WALL.width(ROW, size)
    out = f'<defs><path id="row" d="{WALL.path(ROW, 0, 0, size, eps=.3)}"/></defs>'
    for i in range(int(h / lead) + 1):
        x = -random.uniform(0, step)
        out += "".join(f'<use href="#row" x="{x + k * step:.0f}" y="{(i + .85) * lead:.0f}"/>' for k in range(int((w - x) / step) + 1))
    return svg(w, h, rect(0, 0, w, h, "#fff") + f'<g fill="{INK}">{out}</g>')


def strip_label(text, x, y, size, angle, right=False):
    tw = TYPE.width(text, size)
    x = x - tw if right else x
    a, b, c, d = x - 18, x + tw + 18, y - size * .95, y + size * .42
    e = [(a, c), (b - 3, c + 2), (b, c + 16), (b - 5, c + 31), (b, d), (a + 4, d - 1), (a - 2, d - 18), (a + 3, d - 36)]
    return (f'<g transform="rotate({angle} {(a + b) / 2:.0f} {y})">' + path(poly(e), "#0b0b0c")
            + path(TYPE.path(text, x, y, size, jitter=.8), "#fff") + "</g>")


def figure():
    """ROOM from the source picture, brim carried on to points. x from the middle of the head."""
    alpha = cv2.imread(str(HERE / "ROOM.png"), cv2.IMREAD_UNCHANGED)[..., 3]
    m = np.zeros((720, 920), np.uint8)
    m[:386, 122:768] = alpha
    for pts in ([(126, 30), (60, 32), (126, 49)], [(707, 30), (860, 30), (707, 54)], [(303, 380), (656, 380), (690, 720), (270, 720)]):
        cv2.fillPoly(m, [np.int32(pts)], 255)
    c = max(cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    return poly(cv2.approxPolyDP(c, 1.4, True)[:, 0] - (460, 0))


SMALL = figure()
GLARE = path("M-46 -7Q-34 5-15-1Q-19 11-32 10Q-43 8-46-7ZM46-7Q34 5 15-1Q19 11 32 10Q43 8 46-7Z", "#fff")


# --- Cards. Each drawing sits in a 150 x 150 box around 0,0 and has its own small loop.

def flip(images, seconds):
    """Stop motion: shows one image at a time."""
    n = len(images)
    css = f"@keyframes flip{{0%,{100 / n - .01:.2f}%{{opacity:1}}{100 / n:.2f}%,100%{{opacity:0}}}}"
    out = "".join(f'<g opacity="{int(i == 0)}" style="animation:flip {seconds}s steps(1,end) {i * seconds / n:.2f}s infinite">{g}</g>'
                  for i, g in enumerate(images))
    return out, css


def art_map():
    nodes = [(-58, 0), (-20, -36), (-20, 30), (20, -52), (20, -14), (20, 30), (56, -34), (56, 8), (56, 46)]
    links = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (4, 7), (5, 8)]
    d = "".join(f"M{nodes[a][0]} {nodes[a][1]}L{nodes[b][0]} {nodes[b][1]}" for a, b in links)
    way = "M-58 0L-20 30L20-14L56-34"
    boxes = "".join(rect(x - 8, y - 6, 16, 12, "#0b0b0c") for x, y in nodes)
    unseen = "".join(path(TYPE.path("????", x - 12, y + 20, 11), "#0b0b0c") for x, y in (nodes[3], nodes[7]))
    return (line(d, "#0b0b0c", 2.5) + line(way, RED, 4, 'pathLength="1" class="w"') + boxes + unseen + rect(48, -40, 16, 12, RED),
            "@keyframes way{0%{stroke-dashoffset:1}45%,100%{stroke-dashoffset:0}}.w{stroke-dasharray:1;animation:way 5s steps(8,end) infinite}")


def art_moth():
    half = path("M0-16L-22-44L-70-56L-78-36L-64-8L-32 4L0 4Z", "#0b0b0c") + path("M0 0L-30 5L-54 22L-50 46L-31 55L-11 30L0 14Z", "#0b0b0c")
    vein = line("M-6-12L-62-46M-8-6L-66-30M-8 8L-40 40", "#77777a", 1.5)
    spot = path("M-58-28Q-46-42-32-29Q-44-14-58-28Z", "#e6e6e6") + f'<circle cx="-45" cy="-28.5" r="5" fill="{RED}"/>'
    side = half + vein + spot
    body = path("M-5-20L0-28L5-20L6 12L0 36L-6 12Z", "#0b0b0c") + line("M-2-26Q-10-46-24-54M2-26Q10-46 24-54", "#0b0b0c", 2)
    wings = "".join(f'<g transform="scale({m} 1)"><g class="f">{side}</g></g>' for m in (1, -1))
    return at(4, 0, .86, wings + body), "@keyframes fl{0%,60%,76%,92%,100%{transform:none}68%,84%{transform:scaleX(.72)}}.f{animation:fl 3.4s steps(1,end) infinite}"


def art_orbits():
    css, out = "", f'<circle r="11" fill="#0b0b0c"/><circle r="4" cx="-2" cy="-2" fill="#e6e6e6"/>'
    for i, (a, b, tilt, n, sec, r, c) in enumerate(((30, 12, -22, 18, 6, 4, "#0b0b0c"), (50, 22, 18, 30, 10, 6, RED), (70, 34, -14, 48, 16, 5, "#0b0b0c"))):
        th = np.radians(tilt)
        pts = [(a * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th), a * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th))
               for t in np.arange(n) * 2 * np.pi / n + i * 2]
        css += f"@keyframes m{i}{{" + "".join(f"{k * 100 / n:.2f}%{{transform:translate({x:.1f}px,{y:.1f}px)}}" for k, (x, y) in enumerate(pts)) + "}"
        css += f".m{i}{{transform:translate({pts[0][0]:.1f}px,{pts[0][1]:.1f}px);animation:m{i} {sec}s steps(1,end) infinite}}"
        out += f'<ellipse rx="{a}" ry="{b}" transform="rotate({tilt})" fill="none" stroke="#0b0b0c" stroke-width="2"/><circle class="m{i}" r="{r}" fill="{c}"/>'
    return out + line(cross(-58, -48, 6) + cross(60, 50, 5) + cross(54, -54, 4), "#77777a", 2), css


def art_genome():
    shots = []
    for f in range(8):
        ys, ph = np.linspace(-62, 62, 23), f * np.pi / 8
        a, b = (26 * np.sin(ys / 16 + ph + k) for k in (0, np.pi))
        rungs = "".join(f"M{a[i]:.1f} {ys[i]:.1f}L{b[i]:.1f} {ys[i]:.1f}" for i in range(1, 22, 2) if i != 13)
        cut = f"M{a[13]:.1f} {ys[13]:.1f}L{a[13] * .35:.1f} {ys[13] - 3:.1f}M{b[13]:.1f} {ys[13]:.1f}L{b[13] * .35:.1f} {ys[13] + 3:.1f}"
        strands = "".join("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in zip(s, ys)) for s in (a, b))
        shots.append(line(rungs, "#55555a", 2.5) + line(cut, RED, 4) + line(strands, "#0b0b0c", 5))
    g, css = flip(shots, 2.4)
    return f'<g transform="rotate(24)">{g}</g>', css


def trace(mask, k, x, y):
    """Outlines of a mask, holes too, with the point x, y of the picture at 0,0."""
    found = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]
    return "".join(poly((cv2.approxPolyDP(c, .8, True)[:, 0] - (x, y)) * k) for c in found if cv2.contourArea(c) > 12)


def art_miyuki():
    """Miyuki, traced from her model in the game: MIYUKI.png has one grey for each part and the writing of her talisman."""
    m = cv2.imread(str(HERE / "MIYUKI.png"), cv2.IMREAD_GRAYSCALE)
    m, ink = m[:, :510], m[:, 510:] < 128
    k, x, y = .35, 255, 254
    part = lambda *greys: trace(np.isin(m, greys), k, x, y)
    hair, hat, jacket, face, jaw, eye = 0, 50, 100, 150, 200, 230
    whole = f'<g fill-rule="evenodd">{path(part(hair, hat, jacket, face, jaw, eye), "#0b0b0c")}</g>'
    lines = line(part(jacket) + part(face, jaw, eye), "#55555a", 1.5) + path(part(jaw), "#8a8a8e")
    brim = line("M-49-47L-39-41Q0-55 38-41L49-47M-49-59Q0-79 50-59", "#d2d2d4", 2)
    body = f'<defs><clipPath id="m"><path d="M-80-90H76V90H-80z"/></clipPath></defs><g clip-path="url(#m)">{whole}{lines}</g>'

    def eyes(glow):  # a third larger than hers, or they are lost in the grain
        out = ""
        for half, pupil in ((slice(0, x), (213, 259)), (slice(x, None), (300, 259))):
            one = np.zeros_like(m)
            one[:, half] = m[:, half] == eye
            cx, cy = (c.mean() for c in np.where(one)[::-1])
            out += at((cx - x) * k, (cy - y) * k, 1.35, path(trace(one, k, cx, cy), glow)
                      + f'<circle cx="{(pupil[0] - cx) * k:.1f}" cy="{(pupil[1] - cy) * k:.1f}" r="1.9" fill="#0b0b0c"/>')
        return out

    paper = (path("M-10 0H10V63L4 60L-2 65L-10 61Z", "#f2f2f2", 'stroke="#0b0b0c" stroke-width="2"')
             + f'<g fill-rule="evenodd">{path(trace(ink, .122, 70, -24), RED)}</g>')
    waves, css = flip([f'<g transform="skewX({lean}) scale(1 {tall})">{paper}</g>' for lean, tall in ((0, 1), (3, .99), (8, .93), (5, .97), (0, 1), (-3, .99))], 3)
    return (body + brim + f'<g class="calm">{eyes("#e6e6e6")}</g><g class="mad">{eyes(RED)}</g>' + at(-4, -69, 1, waves),
            css + "@keyframes mad{0%,41%{opacity:1}42%,45%{opacity:0}46%,54%{opacity:1}55%,95%{opacity:0}96%,100%{opacity:1}}"
            "@keyframes calm{0%,54%{opacity:0}55%,91%{opacity:1}92%,100%{opacity:0}}"
            ".mad{animation:mad 3s steps(1,end) infinite}.calm{animation:calm 3s steps(1,end) infinite}")


def art_target():
    who = at(0, -30, .135, f'<path fill="#0b0b0c" d="{SMALL}"/>' + GLARE.replace("<path", '<path transform="translate(0 112) scale(1.5)"'))
    who = f'<g clip-path="url(#t)">{who}</g>'
    box = line("M-60-24V-40H-44M44-40H60V-24M60 32V48H44M-44 48H-60V32", RED, 4)
    tag = path(TYPE.path("ROOM 209cm", -57, -46, 17), "#0b0b0c") + line("M0 74V50", RED, 2)
    return (f'<defs><clipPath id="t"><path d="M-75-75H75V48H-75z"/></clipPath></defs><g class="a">{who}</g><g class="z">{box}{tag}</g>',
            "@keyframes run{0%,30%,100%{transform:none}31%,62%{transform:translate(9px,4px)}63%,99%{transform:translate(-8px,2px)}}"
            ".a,.z{animation:run 4.2s steps(1,end) infinite}.z{animation-delay:.18s}")


def frame(w, h):
    return (rect(0, 0, w, h, INK) + rect(3, 3, w - 6, h - 6, "none", 'stroke="#6f6f73" stroke-width="3"')
            + rect(10, 10, w - 20, h - 20, "none", 'stroke="#e6e6e6" stroke-width="2.5"'))


def tape(text, right, y, angle):
    tw = TAPE.width(text, 24, 5)
    w, h = tw + 28, 36
    x = right - w
    edge = [(0, 0), (w, 0), (w - 4, h * .3), (w, h * .55), (w - 3, h), (0, h), (3, h * .6), (-1, h * .3)]
    return (f'<g transform="rotate({angle} {x + w / 2:.1f} {y + h / 2})">'
            + path(poly([(x + a, y + b) for a, b in edge]), "#f2f2f2", 'stroke="#0b0b0c" stroke-width="2.5"')
            + path(TAPE.path(text, x + 14, y + 27, 24, 5, .7), "#111") + "</g>")


def cards():
    w, h = 560, 196
    arts = (art_map, art_moth, art_orbits, art_genome, art_miyuki, art_target)
    for i, (name, lang, lines) in enumerate(CARDS):
        art, css = arts[i]()
        torn = [(w - 11, 11), (w - 11, h - 11)] + [(w - 170 + random.uniform(-5, 5), y) for y in np.linspace(h - 11, 11, 12)]
        t = TYPE.path(name, 32, 66, 29 if len(name) > 12 else 35, jitter=.5)
        d = "".join(TYPE.path(s, 32, 110 + 31 * k, 22.5, jitter=.4) for k, s in enumerate(lines))
        yield name.lower(), svg(
            w, h, frame(w, h) + path(poly(torn), PAPER) + at(w - 170, 11, 1, dots(110, 158, h - 24, "#8a8a8e"))
             + at(w - 88, h / 2 - 4, 1, art) + path(t, "#fff") + path(d, "#dcdcdc")
             + tape(lang, w - 156, h - 50, (2.5, -2, -3, 2, 1.5, -2.5)[i]), css)


def contact():
    w, h = 1136, 150
    t = TYPE.path("Cry out, so that none may ignore.", 72, 88, 34, jitter=.5)
    x, bars = 712, [""] * 5
    while x < w - 24:
        b = random.choice((2, 3, 3, 5, 8))
        k = abs(np.sin(x * .021) * np.sin(x * .057)) * 48 + 7
        bars[random.randint(0, 4)] += rect(x, -k, b, 2 * k, "#e6e6e6" if random.random() > .12 else RED)
        x += b + random.choice((3, 4, 6))
    css = "@keyframes cry{0%{transform:none}25%{transform:scaleY(.35)}50%{transform:scaleY(1.2)}75%{transform:scaleY(.6)}}" + "".join(
        f".q{i}{{animation:cry 2s steps(1,end) {-i * .75:.2f}s infinite}}" for i in range(5))
    return svg(w, h, frame(w, h) + at(0, h / 2, 1, "".join(f'<g class="q{i}">{g}</g>' for i, g in enumerate(bars))) + rect(36, 62, 17, 25, RED) + path(t, "#fff")
         + tape("DISCORD", w - 40, 57, -2), css)
