"""Films the page the way "Take Care" is filmed: outlines redrawn on every frame, coarse grain, torn picture, few frames.
Run: python tools/vhs.py VIDEO [header strip crowd cards discord]
Needs numpy, opencv-python, pillow, fonttools, playwright with Chrome, and ffmpeg. VIDEO is Take Care, youtu.be/NZh5YxDpuK4."""
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

import draw

OUT = draw.HERE.parent / "assets"
W, H, T0 = 846, 507, 29.9
BLACK = 24
rng = np.random.default_rng(7)
cv2.setNumThreads(2)


# --- The look

def noise(h, w, sigma):
    n = cv2.GaussianBlur(rng.standard_normal((h, w), np.float32), (0, 0), sigma)
    return n / n.std()


def boil(img, amp, cell=16, jump=.8):
    """Shifts the outlines a little, differently on every frame, like a mask cut out by hand again and again."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = (noise(h, w, cell) * amp + noise(h, w, cell / 4) * amp * .35 + rng.normal(0, jump) for _ in "xy")
    dx += cv2.GaussianBlur(rng.standard_normal((h, 1), np.float32), (1, 5), 0) * .5
    return cv2.remap(img, x + dx, y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def grain(img, power=1.0):
    """Soft clumps on the mid tones, black dropouts where they get dark, pale dust on the blacks."""
    h, w = img.shape[:2]
    v = img.astype(np.float32)
    lum = v.max(axis=2)
    mid = np.clip(1 - np.abs(lum - 125) / 125, .12, 1)
    out = v + (noise(h, w, 1.35) * 24 * mid * power)[..., None]
    n = noise(h, w, .8)
    out[(lum > 70) & (lum < 215) & (n < -2.35)] = BLACK
    dust = (lum < 60) & (n > 2.5)
    out[dust] += 38 * power
    return np.clip(out, 0, 255).astype(np.uint8)


def blocky(img, k):
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (round(w / k), round(h / k)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)


def tear(img, other=None, n=5, reach=70):
    """Bands of the picture slip sideways, some are lost to white or to another picture."""
    h, w = img.shape[:2]
    out = img.copy()
    for _ in range(n):
        y, t = int(rng.integers(0, h - 6)), int(rng.choice((3, 6, 12, h // 14, h // 7)))
        out[y:y + t] = np.roll((img if other is None or rng.random() < .4 else other)[y:y + t], int(rng.integers(-reach, reach)), axis=1)
    for _ in range(2):
        y, t, a = int(rng.integers(0, h - 6)), int(rng.choice((2, 4, 8))), int(rng.integers(0, w // 2))
        out[y:y + t, a:a + int(rng.integers(w // 4, w))] = 235
    return out


def over(base, layer, amp=.7):
    """Puts a transparent picture on top, redrawn like everything else."""
    l = boil(layer, amp, 14, .5).astype(np.float32)
    a = l[..., 3:] / 255
    return (base * (1 - a) + l[..., :3] * a).astype(np.uint8)


def save(name, frames, ms, quality, still):
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(OUT / f"{name}.webp", save_all=True, append_images=ims[1:], duration=ms, loop=0, quality=quality, method=4)
    (OUT / "still").mkdir(exist_ok=True)
    ims[still].save(OUT / "still" / f"{name}.webp", quality=70, method=5)
    print(f"{name:22}{len(ims):4} frames {(OUT / f'{name}.webp').stat().st_size / 1024:7.0f} KB", flush=True)


class Camera:
    """Turns the vector parts into pictures, at exact moments of their loops."""

    def __enter__(self):
        self.p = sync_playwright().start()
        self.b = self.p.chromium.launch(channel="chrome")
        return self

    def __exit__(self, *_):
        self.b.close()
        self.p.stop()

    def shoot(self, svg, w, h, zoom=1.0, times=(0,)):
        page = self.b.new_page(viewport={"width": w, "height": h}, device_scale_factor=zoom)
        page.set_content(f'<style>body{{margin:0}}svg{{display:block}}</style>{svg}')
        out = []
        for t in times:
            page.evaluate("""t => document.getAnimations().forEach(a => { const d = a.effect.getComputedTiming().duration;
                a.pause(); a.currentTime = t * d + Math.max(0, Math.ceil(a.effect.getTiming().delay / d)) * d })""", t)
            png = np.frombuffer(page.screenshot(omit_background=True), np.uint8)
            out.append(cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA))
        page.close()
        return out


# --- The video

class Video:
    def __init__(self, file):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-ss", str(T0), "-t", "13", "-i", file, "-vf", f"scale={W}:{H}:flags=area,format=gray",
                              "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        f = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
        change = np.r_[99, [np.abs(a.astype(np.int16) - b).mean() for a, b in zip(f, f[1:])]]
        keep = np.where(change > 1.5)[0]
        self.f, self.t = f[keep], T0 + keep / 29.97

    def cut(self, a, b):
        return [np.repeat(x[..., None], 3, axis=2) for x, t in zip(self.f, self.t) if a <= t < b]

    def close(self):
        """The 21 drawn frames the author loops for the close-up, with the outline of the figure on each."""
        loop = self.cut(38.2, 42)[:21]
        return loop, [outline(x[..., 0]) for x in loop]


def outline(g):
    m = (cv2.GaussianBlur(g, (0, 0), 2) < 46).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    return cv2.drawContours(np.zeros_like(m), [c], -1, 1, -1).astype(bool)


# --- Parts of the page

def header(video, cam):
    k = W / 1280
    layer = lambda body: cam.shoot(draw.svg(W, H, f'<g transform="scale({k})">{body}</g>'), W, H)[0]
    left = layer(draw.strip_label("Can you picture", 46, 330, 42, -1.2) + draw.strip_label("an empty room", 46, 396, 42, .8))
    right = layer(draw.strip_label("with yourself", 1240, 330, 42, 1.1, True) + draw.strip_label("at the center?", 1240, 396, 42, -.9, True))
    text, size, x0, y0 = "I don't know.", 40, 566, 668
    answer = layer(draw.path(draw.TYPE.path(text, x0, y0, size, jitter=.8), "#f2f2f2"))
    ends = [int((x0 + draw.TYPE.width(text[:i], size)) * k) if i else 0 for i in range(len(text) + 1)]
    walls = [np.repeat(np.minimum(x[..., :1], 150), 3, axis=2) for x in cam.shoot(draw.wall(W, H, 17, 19), W, H)]

    frames, ms = [], []
    for a, b, d in ((33.4, 34.33, 95), (34.33, 37.35, 85)):
        part = video.cut(a, b)
        frames += part
        ms += [d] * len(part)
    first = len(frames)
    loop, shapes = video.close()
    full = {*range(38, 40), *range(52, 56), *range(66, 79)}  # the room is full for a moment, each time for longer
    for i in range(84):
        f, m = loop[i % 21], shapes[i % 21]
        if i in full:
            f = np.where(m[..., None], f, grain(boil(np.roll(walls[0], int(rng.integers(-40, 40)), axis=1), 1.2), .8))
        typed = min(max(i - 17, 0), len(text))
        if i >= 5:
            f = over(f, left)
        if i >= 9:
            f = over(f, right)
        if typed:
            part = answer.copy()
            part[:, ends[typed]:] = 0
            f = over(f, part, .5)
        if i >= 14 and (i // 5) % 2 == 0 or 17 <= i < 31:
            x, y = max(ends[typed], int(x0 * k)) + 5, int(y0 * k) + int(rng.integers(-1, 2))
            f[y - 16:y, x:x + 11] = (208, 2, 27)
        if i in (38, 52, 66, 80, 81, 82, 83):
            f = tear(f, frames[(i * 7) % first] if i > 79 else None, 7 if i > 79 else 4)
        frames.append(f)
        ms.append(70)
    save("room", frames, ms, 36, first + 45)


def strip(video, cam):
    tw, th, gap, n = 300, 180, 18, 24
    loop, _ = video.close()
    shots = [(video.cut(30, 31.05), (0, 0, W, H)), (video.cut(31.05, 33.4), (20, 0, 400, 240)),
             (video.cut(34.45, 37.0), (270, 118, 300, 180)), (loop, (350, 92, 200, 120))]
    out = []
    for i in range(n):
        row = np.zeros((th, 4 * tw + 3 * gap, 4), np.uint8)
        for j, (part, (x, y, w, h)) in enumerate(shots):
            tile = cv2.resize(part[i % len(part)][y:y + h, x:x + w], (tw, th), interpolation=cv2.INTER_AREA if w > tw else cv2.INTER_NEAREST).copy()
            if (i + j * 7) % n == 5:
                tile = tear(tile, None, 4, 40)
            cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), (111, 111, 115), 5)
            row[:, j * (tw + gap):j * (tw + gap) + tw] = np.dstack([tile, np.full((th, tw), 255, np.uint8)])
        out.append(row)
    save("frames", out, 100, 45, 0)


def sprites(video):
    """The close-up figure cut out of the video: brim carried on to points, body carried on downwards."""
    out = []
    loop, shapes = video.close()
    for f, m in zip(loop, shapes):
        pad, low = 130, 420
        a = np.zeros((H + low, W + 2 * pad), np.uint8)
        a[:H, pad:pad + W] = m * 255
        for col, tip in ((1, -pad + 6), (W - 2, W + pad - 6)):
            ys = np.where(m[:200, col])[0]
            if len(ys):
                cv2.fillPoly(a, [np.int32([(col + pad, ys[0]), (tip + pad, ys[0] + 4), (col + pad, ys[-1])])], 255)
        xs = np.where(m[H - 4])[0]
        cv2.fillPoly(a, [np.int32([(xs[0] + pad, H - 5), (xs[-1] + pad, H - 5), (xs[-1] + pad + 40, H + low), (xs[0] + pad - 40, H + low)])], 255)
        g = np.full(a.shape, BLACK, np.uint8)
        g[90:190, pad + 350:pad + 560] = np.clip(f[90:190, 350:560, 0] * 1.6 - 14, BLACK, 255)
        out.append((g, a))
    return out


def crowd(video, cam):
    h, n, k0 = 290, 21, W / 1280
    who = [(120, 60, .30), (365, 34, .33), (905, 40, .32), (1160, 66, .29), (640, 50, .28), (60, 138, .44), (330, 128, .43), (600, 142, .44),
           (870, 130, .45), (1145, 138, .46), (70, 224, .50), (400, 232, .52), (930, 226, .54), (1235, 218, .52), (660, 208, .66)]
    wall = np.repeat(np.minimum(cam.shoot(draw.wall(W, h, 17, 19), W, h)[0][..., :1], 150), 3, axis=2)
    cut, small = sprites(video), {}
    for i, (_, _, k) in enumerate(who):
        s = k * k0 * 646 / W
        small[i] = [tuple(cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for p in c) for c in cut]
    code = {"H": "....", "E": ".", "L": ".-..", "O": "---", "A": ".-", "N": "-.", "D": "-..", "G": "--.", "B": "-...", "Y": "-.--"}
    marks, x, u = [], 0, 4
    for word in "HELLO AND GOODBYE".split():
        for c in word:
            for m in code[c]:
                marks.append((x, u if m == "." else 3 * u))
                x += marks[-1][1] + u
            x += 2 * u
        x += 4 * u
    left = (W - marks[-1][0] - marks[-1][1]) // 2
    out = []
    for i in range(n):
        f = np.full((h + 400, W + 800, 3), BLACK, np.uint8)
        f[:h, 400:400 + W] = boil(wall, 1)
        for j, (x, y, k) in enumerate(who):
            if j in (5, 10):
                f[int((148, 240)[j == 10] * k0):] = BLACK
            g, a = small[j][(i + j * 8) % 21]
            g = g.copy()
            if (i + j * 5) % n < 2:
                g[:] = BLACK  # blinks
            hh, ww = a.shape
            x0, y0 = 400 + int(x * k0) - ww // 2, int(y * k0) - int(28 * k * k0)
            y1 = max(y0, 0)
            a, g = a[y1 - y0:h - y0 + 60], g[y1 - y0:h - y0 + 60]
            box = f[y1:y1 + a.shape[0], x0:x0 + ww]
            box[cv2.dilate(a, np.ones((5, 5), np.uint8)) > 90] = 150
            box[a > 127] = g[a > 127][:, None]
            if j == 10:
                lit = (a > 127) & (g > 60)
                box[lit] = (208, 2, 27)
        f = f[:h, 400:400 + W]
        for x, w in marks:
            f[h - 16:h - 11, left + x:left + x + w] = (208, 2, 27) if (x, w) == marks[-1] else 185
        f = grain(blocky(boil(f, .5, jump=.4), 1.25), .9)
        out.append(tear(f, None, 3, 40) if i in (6, 7) else f)
    save("crowd", out, 100, 42, 0)


def film(cam, name, svg, w, h, zoom, shift, seconds=3.0, n=24, quality=45):
    out = []
    for i, f in enumerate(cam.shoot(svg, w, h, zoom, [i / n for i in range(n)])):
        f = grain(blocky(boil(f[..., :3], .85, 18, .5), 1.12), .9)
        if (i + shift) % n in (3, 4, 15):
            f = tear(f, None, 3, 36)
        out.append(f)
    save(name, out, int(seconds * 1000 / n), quality, 0)


def main():
    parts = sys.argv[2:] or ["header", "strip", "crowd", "cards", "discord"]
    OUT.mkdir(exist_ok=True)
    video = Video(sys.argv[1]) if {"header", "strip", "crowd"} & {*parts} else None
    with Camera() as cam:
        for p in parts:
            if p == "cards":
                for i, (name, svg) in enumerate(draw.cards()):
                    film(cam, name, svg, 560, 196, 1.1, i * 5)
            elif p == "discord":
                film(cam, "discord", draw.contact(), 1136, 150, 1, 11, 2.0, 16)
            else:
                {"header": header, "strip": strip, "crowd": crowd}[p](video, cam)


if __name__ == "__main__":
    main()
