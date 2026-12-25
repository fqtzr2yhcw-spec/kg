"""Contact sheet of a batch's hero renders in a grid, each with its number, name and type.

usage: python3 massing/heroes.py OUT.png "Title" key|No.|Name|type ...   (reads out/massing/<key>/hero.png)"""
import os
import sys
from PIL import Image, ImageDraw, ImageFont

out, title, items = sys.argv[1], sys.argv[2], [a.split("|") for a in sys.argv[3:]]
F = "/usr/share/fonts/truetype/dejavu/"
ft, fn, fs = (ImageFont.truetype(F + n, s) for n, s in (("DejaVuSans-Bold.ttf", 40), ("DejaVuSans-Bold.ttf", 25), ("DejaVuSans.ttf", 21)))
COLS, W, H, CAP, GAP, HEAD = 3, 840, 577, 74, 12, 84
rows = (len(items) + COLS - 1) // COLS
sheet = Image.new("RGB", (COLS * W + (COLS + 1) * GAP, HEAD + rows * (H + CAP + GAP)), "white")
dr = ImageDraw.Draw(sheet)
dr.text((GAP + 8, 20), title, font=ft, fill="#222")
for i, (key, no, name, kind) in enumerate(items):
    im = Image.open(os.path.join("out", "massing", key, "hero.png")).convert("RGB")
    x, y = GAP + (i % COLS) * (W + GAP), HEAD + (i // COLS) * (H + CAP + GAP)
    sheet.paste(im.resize((W, H), Image.LANCZOS), (x, y))
    dr.text((x + 8, y + H + 6), f"{no}  {name}", font=fn, fill="#222")
    dr.text((x + 8, y + H + 38), kind, font=fs, fill="#444")
sheet.save(out)
print(out, sheet.size)
