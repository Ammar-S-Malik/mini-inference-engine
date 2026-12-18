"""Render the demo video from a trace written by demo_record.py.

Top: static batching. Bottom: continuous batching. Both replay the real GPU
trace on one shared clock, slowed down so the eye can follow it. Every bar is a
real request in a real slot; the text inside it is what GPT-2 generated.

Everything is drawn in logical pixels and scaled by k at draw time, so text is
rendered sharp at any output size (YouTube keeps far more detail in 4K uploads).

Usage:  python demo_render.py demo/trace_fp16.json                -> demo/demo_4k.mp4 (16:9, 3840x2160)
        python demo_render.py demo/trace_fp16.json --portrait     -> demo/demo_portrait.mp4 (4:5, 2160x2700)
        python demo_render.py demo/trace_fp16.json --stills       -> demo/still.png, demo/youtube_thumbnail.png
Needs Pillow and imageio-ffmpeg (pip install imageio-ffmpeg).
"""
import bisect
import json
import statistics
import subprocess
import sys

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1350, 30
SIM_SECONDS = 22.0  # video length of the replay (the slower policy sets the pace)
INTRO, HOLD, OUTRO = 4.0, 2.0, 7.0
FADE = 0.4
REPO = "github.com/Ammar-S-Malik/mini-inference-engine"
MAX_TOKENS = 256  # full bar width

BG = (13, 15, 21)
PANEL = (22, 25, 34)
TRACK = (34, 38, 50)
TEXT = (232, 234, 240)
MUTED = (140, 146, 162)
DIM = (92, 98, 114)
IDLE_BAD = (70, 30, 34)
STATIC = (247, 151, 61)
CONT = (56, 214, 196)
PALETTE = [(99, 140, 255), (167, 120, 255), (255, 112, 166), (255, 168, 76), (90, 200, 120),
           (70, 190, 230), (230, 200, 80), (240, 110, 90)]

F = "C:/Windows/Fonts/"


_fonts = {}


def font(name, size):
    return (name, size)  # loaded at draw time at the right scale


def load(spec, k):
    key = (spec, round(spec[1] * k))
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(F + spec[0], key[1])
    return _fonts[key]


class Draw:
    """ImageDraw in logical pixels: every coordinate and font size is multiplied by k."""

    def __init__(self, img, k):
        self.d, self.k = ImageDraw.Draw(img), k

    def text(self, xy, s, font, fill):
        self.d.text((xy[0] * self.k, xy[1] * self.k), s, font=load(font, self.k), fill=fill)

    def textlength(self, s, font):
        return self.d.textlength(s, font=load(font, self.k)) / self.k

    def rounded_rectangle(self, box, r, fill):
        self.d.rounded_rectangle([v * self.k for v in box], r * self.k, fill=fill)

    def ellipse(self, box, fill):
        self.d.ellipse([v * self.k for v in box], fill=fill)


def canvas(w, h, k):
    img = Image.new("RGB", (round(w * k), round(h * k)), BG)
    return img, Draw(img, k)


f_hero = font("seguibl.ttf", 64)
f_h1 = font("seguibl.ttf", 46)
f_h2 = font("seguisb.ttf", 34)
f_body = font("segoeui.ttf", 27)
f_small = font("segoeui.ttf", 22)
f_stat = font("seguisb.ttf", 26)
f_big = font("seguibl.ttf", 88)
f_mono = font("consola.ttf", 17)
f_clock = font("consolab.ttf", 26)


class Run:
    def __init__(self, d):
        self.d = d
        self.events = d["events"]
        self.times = [e["t"] for e in self.events]
        self.reqs = d["requests"]
        self.total = d["stats"]["seconds"]

    def state(self, t):
        i = bisect.bisect_right(self.times, t) - 1
        return self.events[i] if i >= 0 else None

    def waiting(self, t):
        return sum(1 for r in self.reqs if r["arrival"] <= t and r["t_first"] > t)

    def done(self, t):
        return sum(1 for r in self.reqs if r["t_done"] <= t)

    def ttft_p50(self, t):
        xs = [r["t_first"] - r["arrival"] for r in self.reqs if r["t_first"] <= t]
        return statistics.median(xs) if xs else None


def ms(x):
    return f"{x * 1e3:,.0f} ms" if x < 1 else f"{x:.2f} s"


def text_w(d, s, f):
    return d.textlength(s, font=f)


def centered(d, y, s, f, fill):
    d.text(((W - text_w(d, s, f)) / 2, y), s, font=f, fill=fill)


def fit_tail(d, s, f, width):
    """Rightmost part of s that fits in width (so the newest tokens show)."""
    s = " ".join(s.split())
    if text_w(d, s, f) <= width:
        return s
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi) // 2
        if text_w(d, "…" + s[mid:], f) <= width:
            hi = mid
        else:
            lo = mid + 1
    return "…" + s[lo:]


def mix(c, k, base=PANEL):
    return tuple(int(base[i] + (c[i] - base[i]) * k) for i in range(3))


def panel(d, y0, run, t, title, subtitle, accent, idle_msg, n_req, idle_is_waste):
    x0, x1 = 40, W - 40
    h = 570
    d.rounded_rectangle((x0, y0, x1, y0 + h), 22, fill=PANEL)
    d.rounded_rectangle((x0, y0, x0 + 8, y0 + h), 4, fill=accent)
    d.text((x0 + 34, y0 + 16), title, font=f_h2, fill=accent)
    d.text((x0 + 34, y0 + 58), subtitle, font=f_small, fill=MUTED)

    # waiting queue
    n_wait = run.waiting(t)
    qy = y0 + 98
    d.text((x0 + 34, qy), "Queue", font=f_small, fill=MUTED)
    qx = x0 + 120
    for k in range(min(n_wait, 26)):
        cx = qx + k * 26
        d.ellipse((cx, qy + 6, cx + 16, qy + 22), fill=mix(accent, 0.85))
    if n_wait > 26:
        d.text((qx + 26 * 26 + 4, qy), f"+{n_wait - 26}", font=f_small, fill=MUTED)
    if n_wait == 0:
        d.text((qx, qy), "empty", font=f_small, fill=DIM)

    # slots
    ev = run.state(t)
    finished = t >= run.total
    slots = ev["slots"] if ev and not finished else [None] * 8
    any_active = any(s is not None for s in slots)
    sy = y0 + 138
    row_h, gap = 34, 8
    bx0, bx1 = x0 + 120, x1 - 30
    for i, s in enumerate(slots):
        y = sy + i * (row_h + gap)
        d.text((x0 + 34, y + 3), f"Slot {i + 1}", font=f_small, fill=MUTED)
        if s is None:
            if any_active and not finished and idle_is_waste:
                d.rounded_rectangle((bx0, y, bx1, y + row_h), 8, fill=IDLE_BAD)
                d.text((bx0 + 14, y + 4), idle_msg, font=f_small, fill=(222, 140, 140))
            else:
                d.rounded_rectangle((bx0, y, bx1, y + row_h), 8, fill=TRACK)
                d.text((bx0 + 14, y + 4), "idle" if not finished else "", font=f_small, fill=DIM)
            continue
        rid, ntok = s
        r = run.reqs[rid]
        col = PALETTE[rid % len(PALETTE)]
        full = bx0 + (bx1 - bx0) * r["max_new_tokens"] / MAX_TOKENS
        cur = bx0 + (bx1 - bx0) * ntok / MAX_TOKENS
        d.rounded_rectangle((bx0, y, bx1, y + row_h), 8, fill=TRACK)
        d.rounded_rectangle((bx0, y, full, y + row_h), 8, fill=mix(col, 0.28, TRACK))
        d.rounded_rectangle((bx0, y, max(cur, bx0 + 16), y + row_h), 8, fill=mix(col, 0.75, TRACK))
        label = f"{ntok}/{r['max_new_tokens']}"
        lw = text_w(d, label, f_mono)
        tail = fit_tail(d, r["text"][min(ntok, len(r["text"]) - 1)], f_mono, bx1 - bx0 - lw - 40)
        d.text((bx0 + 12, y + 7), tail, font=f_mono, fill=(245, 246, 250))
        d.text((bx1 - lw - 12, y + 7), label, font=f_mono, fill=(200, 204, 214))

    # stats
    st_y = y0 + h - 50
    done = run.done(t)
    p50 = run.ttft_p50(t)
    tok = ev["tokens"] if ev else 0
    tt = min(t, run.total)
    tps = tok / tt if tt > 0.05 else 0
    cols = [("Done", f"{done}/{n_req}"), ("Throughput", f"{tps:,.0f} tok/s"),
            ("Median wait for 1st token", ms(p50) if p50 is not None else "-")]
    xs = [x0 + 34, x0 + 250, x0 + 560]
    for (k, v), x in zip(cols, xs):
        d.text((x, st_y - 26), k, font=f_small, fill=DIM)
        d.text((x, st_y), v, font=f_stat, fill=TEXT)
    if finished:
        badge = f"All {n_req} done in {run.total:.2f} s"
        bw = text_w(d, badge, f_stat) + 36
        d.rounded_rectangle((x1 - bw - 26, y0 + 18, x1 - 26, y0 + 62), 22, fill=mix(accent, 0.25))
        d.text((x1 - bw - 8, y0 + 24), badge, font=f_stat, fill=accent)


def sim_frame(data, t, slow, k=1):
    img, d = canvas(W, H, k)
    st, co = data["runs"]["static"], data["runs"]["continuous"]
    n = len(st.reqs)
    d.text((40, 24), "Same GPU. Same model. Same kernels.", font=f_h1, fill=TEXT)
    d.text((40, 84), "Only the scheduler is different.", font=f_body, fill=MUTED)
    sl = f"GPU time, {slow:.0f}x slow-mo"
    clock = f"t = {t:4.2f} s"
    cw = text_w(d, clock, f_clock)
    d.text((W - 40 - cw, 84), clock, font=f_clock, fill=TEXT)
    d.text((W - 40 - cw - 14 - text_w(d, sl, f_small), 88), sl, font=f_small, fill=DIM)
    panel(d, 132, st, t, "Static batching",
          "A new batch starts only when every request in the old one is done.",
          STATIC, "idle: waiting for the slowest request in the batch", n, True)
    panel(d, 714, co, t, "Continuous batching",
          "A finished request frees its slot at once; the next one moves in.",
          CONT, "idle", n, False)
    foot = f"Real trace: {n} requests arriving at random, 8 slots · GPT-2 124M · {data['gpu']} · {data['dtype']}"
    centered(d, 1292, foot, f_small, DIM)
    centered(d, 1318, REPO, f_small, MUTED)
    return img


def intro_frame(data, k=1):
    img, d = canvas(W, H, k)
    centered(d, 400, "I built an LLM inference", f_hero, TEXT)
    centered(d, 478, "engine from scratch", f_hero, TEXT)
    centered(d, 590, "GPT-2 · PyTorch · one consumer GPU", f_h2, MUTED)
    lines = ["KV cache  ·  batching  ·  continuous batching  ·  CUDA graphs",
             "every step verified against HuggingFace"]
    centered(d, 700, lines[0], f_body, CONT)
    centered(d, 742, lines[1], f_body, MUTED)
    centered(d, 880, "Watch what one scheduling change does:", f_body, TEXT)
    centered(d, 1290, REPO, f_small, MUTED)
    return img


def outro_frame(data, k=1):
    img, d = canvas(W, H, k)
    st, co = data["runs"]["static"], data["runs"]["continuous"]
    centered(d, 150, "Same requests, same GPU", f_h1, TEXT)
    s_tt, c_tt = st.d["stats"]["ttft_p50"], co.d["stats"]["ttft_p50"]
    rows = [
        ("Median wait for first token", ms(s_tt), ms(c_tt), f"{s_tt / c_tt:.0f}x faster"),
        ("Time to serve all requests", ms(st.total), ms(co.total), f"{st.total / co.total:.1f}x faster"),
    ]
    y = 290
    for label, a, b, gain in rows:
        d.rounded_rectangle((60, y, W - 60, y + 196), 24, fill=PANEL)
        d.text((100, y + 26), label, font=f_body, fill=MUTED)
        d.text((100, y + 80), a, font=f_h1, fill=STATIC)
        d.text((100, y + 140), "static", font=f_small, fill=DIM)
        bw = text_w(d, b, f_h1)
        d.text((W / 2 - bw / 2, y + 80), b, font=f_h1, fill=CONT)
        d.text((W / 2 - text_w(d, "continuous", f_small) / 2, y + 140), "continuous", font=f_small, fill=DIM)
        gw = text_w(d, gain, f_h2)
        d.text((W - 100 - gw, y + 86), gain, font=f_h2, fill=TEXT)
        y += 226
    centered(d, 800, "Also in the engine (full benchmarks in the repo):", f_body, MUTED)
    facts = ["5.3x faster than a HuggingFace loop on a single request",
             "23,692 tokens/s at batch 64",
             "Greedy output matches HuggingFace token for token"]
    for k, s in enumerate(facts):
        centered(d, 852 + k * 46, s, f_body, TEXT)
    centered(d, 1080, REPO, f_h2, CONT)
    return img


def fade(img, a):
    if a >= 1:
        return img
    return Image.blend(Image.new("RGB", img.size, BG), img, max(0.0, a))


def wrap(d, s, f, width):
    lines, cur = [], ""
    for w in s.split():
        if cur and d.textlength(cur + " " + w, f) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


LW, LH = 1920, 1080  # logical size of the 16:9 frame


def landscape_side(data, k):
    """Left column shown next to the replay in the 16:9 video."""
    img, d = canvas(LW, LH, k)
    x, wid = 100, 840
    d.text((x, 110), "MiniInfer: an LLM inference engine built from scratch", f_body, MUTED)
    d.text((x, 170), "Watch the red.", font("seguibl.ttf", 84), TEXT)
    y = 290
    for line in wrap(d, "Red slots are GPU time spent doing nothing.", font("segoeui.ttf", 36), wid):
        d.text((x, y), line, font("segoeui.ttf", 36), TEXT)
        y += 48
    y += 50
    for col, head, body in (
        (STATIC, "Static batching (top)",
         "A new batch can only start when every request in the current one is done, "
         "so one long answer holds up everyone."),
        (CONT, "Continuous batching (bottom)",
         "The moment a request finishes, the next one in the queue takes its slot."),
    ):
        d.rounded_rectangle((x, y + 8, x + 10, y + 50), 4, col)
        d.text((x + 34, y), head, f_h2, col)
        y += 58
        for line in wrap(d, body, f_body, wid - 34):
            d.text((x + 34, y), line, f_body, MUTED)
            y += 38
        y += 44
    d.text((x, LH - 110), f"Real GPU trace · GPT-2 124M · {data['gpu']} · {data['dtype']}", f_small, DIM)
    d.text((x, LH - 76), REPO, f_small, MUTED)
    return img


class Frames:
    def __init__(self, data, landscape, k):
        self.data, self.landscape = data, landscape
        self.t_end = max(r.total for r in data["runs"].values())
        self.slow = SIM_SECONDS / self.t_end
        if landscape:
            self.size = (round(LW * k), round(LH * k))
            self.pk = LH * k / H  # portrait content drawn to fill the frame height
            self.side = landscape_side(data, k)
            self.px = self.size[0] - round(W * self.pk) - round(60 * k)
        else:
            self.size = (round(W * k), round(H * k))
            self.pk = k

    def _place(self, portrait, beside):
        if not self.landscape:
            return portrait
        if beside:
            img = self.side.copy()
            img.paste(portrait, (self.px, 0))
        else:
            img = Image.new("RGB", self.size, BG)
            img.paste(portrait, ((self.size[0] - portrait.width) // 2, 0))
        return img

    def intro(self):
        return self._place(intro_frame(self.data, self.pk), False)

    def outro(self):
        return self._place(outro_frame(self.data, self.pk), False)

    def sim(self, t):
        return self._place(sim_frame(self.data, t, self.slow, self.pk), True)


def load_trace(path):
    data = json.load(open(path, encoding="utf-8"))
    data["runs"] = {k: Run(v) for k, v in data["runs"].items()}
    return data


def render(data, out, landscape, k):
    fr = Frames(data, landscape, k)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    w, h = fr.size
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "medium", "-tune", "animation",
                             "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    f = FADE * FPS

    def emit(img):
        proc.stdin.write(img.tobytes())

    intro = fr.intro()
    ni = int(INTRO * FPS)
    for i in range(ni):
        emit(fade(intro, min(i / f, (ni - i) / f)))
    ns = int((SIM_SECONDS + HOLD) * FPS)
    for i in range(ns):
        emit(fade(fr.sim(min(i / FPS / fr.slow, fr.t_end)), min(i / f, (ns - i) / f)))
    outro = fr.outro()
    no = int(OUTRO * FPS)
    for i in range(no):
        emit(fade(outro, i / f))
    proc.stdin.close()
    proc.wait()
    print(f"wrote {out}: {w}x{h}, {(ni + ns + no) / FPS:.1f} s, replay {fr.slow:.1f}x slower than real time")


def best_still_time(data):
    """A moment after continuous has finished where static shows the most idle slots."""
    st, co = data["runs"]["static"], data["runs"]["continuous"]
    best, best_t = -1, co.total
    for e in st.events:
        if e["t"] <= co.total * 1.02 or e["kind"] != "decode":
            continue
        busy = sum(s is not None for s in e["slots"])
        idle = len(e["slots"]) - busy
        if busy and idle > best:
            best, best_t = idle, e["t"] + 1e-6
    return best_t


def thumbnail(data, t, k=1.5):
    """16:9 YouTube thumbnail (1920x1080 at k=1.5): headline left, the replay right."""
    TW, TH = 1280, 720
    img, d = canvas(TW, TH, k)
    pk = TH * k / H
    sim = sim_frame(data, t, SIM_SECONDS / max(r.total for r in data["runs"].values()), pk)
    img.paste(sim, (img.width - sim.width, 0))
    st, co = data["runs"]["static"], data["runs"]["continuous"]
    gain = st.d["stats"]["ttft_p50"] / co.d["stats"]["ttft_p50"]
    x = 52
    d.text((x, 70), "Same GPU.", font("seguibl.ttf", 70), TEXT)
    d.text((x, 150), "Same model.", font("seguibl.ttf", 70), TEXT)
    d.text((x, 230), "New scheduler.", font("seguibl.ttf", 70), CONT)
    d.text((x, 360), f"{gain:.0f}x", font("seguibl.ttf", 150), CONT)
    d.text((x, 545), "faster first token", font("seguisb.ttf", 42), TEXT)
    d.text((x, 620), "LLM inference engine, built from scratch", font("segoeui.ttf", 26), MUTED)
    return img


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data = load_trace(args[0] if args else "demo/trace_fp16.json")
    if "--stills" in sys.argv:
        t = best_still_time(data)
        slow = SIM_SECONDS / max(r.total for r in data["runs"].values())
        sim_frame(data, t, slow, 2).save("demo/still.png")
        thumbnail(data, t).save("demo/youtube_thumbnail.png")
        print("wrote demo/still.png (2160x2700) and demo/youtube_thumbnail.png (1920x1080)")
    elif "--frames" in sys.argv:  # quick previews at 1x
        fr = Frames(data, "--portrait" not in sys.argv, 1)
        fr.intro().save("demo/frame_intro.png")
        for frac in (0.12, 0.45, 0.9):
            fr.sim(fr.t_end * frac).save(f"demo/frame_sim_{int(frac * 100)}.png")
        fr.outro().save("demo/frame_outro.png")
        print("wrote preview frames")
    else:
        portrait = "--portrait" in sys.argv
        out = args[1] if len(args) > 1 else ("demo/demo_portrait.mp4" if portrait else "demo/demo_4k.mp4")
        render(data, out, not portrait, 2)
