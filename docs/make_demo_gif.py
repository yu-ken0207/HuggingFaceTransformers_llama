"""Draw docs/play-alfworld.gif: a real terminal recording, as a GIF that keeps its timing.

Record a run with util-linux `script` (the service must be running), then draw it with Pillow:

    script -q --log-out play.out --log-timing play.tm -c "python play_alfworld.py 2>/dev/null" > /dev/null
    python docs/make_demo_gif.py play.out play.tm docs/play-alfworld.gif "python play_alfworld.py"

The last argument is the command shown being typed before the output. The output appears at the
recorded pace; pauses longer than 3 s are shortened to 3 s.
"""
import sys
from PIL import Image, ImageDraw, ImageFont

out_path, tm_path, gif, cmd = sys.argv[1:5]
raw = open(out_path, "rb").read()
data = raw.split(b"\n", 1)[1]                      # drop "Script started ..."
data = data[:data.rfind(b"\nScript done")]           # drop "Script done ..."
chunks, pos = [], 0
for line in open(tm_path):
    d, n = line.split()
    chunks.append((float(d), data[pos:pos + int(n)].decode("utf-8", "replace").replace("\r", "")))
    pos += int(n)

FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
BOLD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 15)
CW = FONT.getlength("x")
COLS, ROWS, LH, PAD, BAR = 122, 34, 21, 18, 34
W, H = int(PAD * 2 + CW * COLS), PAD * 2 + BAR + LH * ROWS
BG, FG, MUTED, GREEN, PROMPT = "#0d1117", "#e6edf3", "#8b949e", "#3fb950", "#58a6ff"


def frame(lines, cursor):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, BAR), fill="#161b22")
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse((14 + i * 20, 11, 26 + i * 20, 23), fill=c)
    d.text((90, 9), "terminal  (llama_api_service_lora running on 127.0.0.1)", font=FONT, fill=MUTED)
    shown = lines[-ROWS:]
    for r, line in enumerate(shown):
        y = BAR + PAD + r * LH
        if line.startswith("$ "):
            d.text((PAD, y), "$", font=BOLD, fill=PROMPT)
            d.text((PAD + CW * 2, y), line[2:], font=FONT, fill=FG)
        elif line[:3].strip().isdigit() and " > " in line[:6]:
            d.text((PAD, y), line, font=BOLD, fill=GREEN)
        elif line.startswith("Task finished"):
            d.text((PAD, y), line, font=BOLD, fill="#f0b429")
        else:
            d.text((PAD, y), line, font=FONT, fill=FG if not line.startswith("     ") else MUTED)
    if cursor:
        r = len(shown) - 1
        x = PAD + CW * len(shown[-1])
        d.rectangle((x, BAR + PAD + r * LH + 2, x + CW - 1, BAR + PAD + r * LH + 18), fill=FG)
    return img.convert("P", palette=Image.ADAPTIVE, colors=64)


frames, durs = [], []
lines = ["$ "]
frames.append(frame(lines, True)); durs.append(800)
for ch in cmd:                                        # the command, typed
    lines[-1] += ch
    frames.append(frame(lines, True)); durs.append(45)
durs[-1] = 500
text = ""
for delay, chunk in chunks:                           # the recorded output, at its real pace
    durs[-1] += int(min(delay, 3.0) * 1000)
    text += chunk
    lines = [lines[0]] + text.split("\n")
    frames.append(frame(lines, False)); durs.append(100)
durs[-1] = 5000
frames[0].save(gif, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
print(gif, len(frames), "frames", sum(durs) / 1000, "s")
