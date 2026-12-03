"""One-off: generate HumanizePro's app icon (gradient rounded square, HP)."""

from PIL import Image, ImageDraw, ImageFont

SIZE = 256
img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# gradient background (indigo -> violet), rounded corners
top = (108, 140, 255)
bottom = (79, 110, 247)
radius = 56
for y in range(SIZE):
    t = y / SIZE
    r = int(top[0] + (bottom[0] - top[0]) * t)
    g = int(top[1] + (bottom[1] - top[1]) * t)
    b = int(top[2] + (bottom[2] - top[2]) * t)
    d.line([(0, y), (SIZE, y)], fill=(r, g, b, 255))

# apply rounded-corner mask
mask = Image.new("L", (SIZE, SIZE), 0)
ImageDraw.Draw(mask).rounded_rectangle([0, 0, SIZE - 1, SIZE - 1],
                                       radius=radius, fill=255)
img.putalpha(mask)

# "HP" monogram
text = "HP"
try:
    font = ImageFont.truetype("segoeuib.ttf", 108)
except OSError:
    font = ImageFont.load_default()
bbox = d.textbbox((0, 0), text, font=font)
w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
d.text(((SIZE - w) / 2 - bbox[0], (SIZE - h) / 2 - bbox[1]), text,
       font=font, fill=(255, 255, 255, 255))

img.save("humanizepro.ico", sizes=[(16, 16), (24, 24), (32, 32),
                                   (48, 48), (64, 64), (128, 128), (256, 256)])
img.save("humanizepro.png")
print("icon written")
