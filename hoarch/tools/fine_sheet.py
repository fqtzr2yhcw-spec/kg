import sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, '/home/user/kg/hoarch')
from hoarch.packs import PACKS
out, view, keys = sys.argv[1], sys.argv[2], sys.argv[3:]
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
except Exception:
    font = ImageFont.load_default()
tiles = []
for k in keys:
    im = Image.open(f'/home/user/kg/hoarch/out/{k}/renders/{view}.png').convert('RGB')
    w, h = im.size
    cw, ch = w, h
    im = im.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)).resize((640, 400))
    d = ImageDraw.Draw(im)
    t = PACKS[k]['title'] + {'flatcar load': ' (load)', 'scenery': ' (scenery)', 'detail pack': ' (detail pack)'}.get(PACKS[k]['kind'], '')
    d.rectangle([0, 0, 640, 32], fill=(255, 255, 255))
    d.text((8, 4), t, fill=(20, 20, 20), font=font)
    tiles.append(im)
cols = 4
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new('RGB', (cols * 640, rows * 400), 'white')
for i, im in enumerate(tiles):
    sheet.paste(im, ((i % cols) * 640, (i // cols) * 400))
sheet.save(out, quality=88)
