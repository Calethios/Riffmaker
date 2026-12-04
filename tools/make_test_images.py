"""Neutral test pictures: moody gradient 'landscapes' with mountains and a moon."""
import numpy as np, sys
from PIL import Image, ImageDraw, ImageFilter
out = sys.argv[1]
rng = np.random.default_rng(5)
palettes = [((30,10,10),(160,60,30)), ((10,15,35),(70,90,140)), ((15,25,15),(90,120,70)), ((25,15,35),(150,80,140))]
for k,(top,bot) in enumerate(palettes):
    W,H = 1600, 1000
    y = np.linspace(0,1,H)[:,None,None]
    img = (np.array(top)*(1-y) + np.array(bot)*y) * np.ones((1,W,1))
    im = Image.fromarray(img.astype(np.uint8)); d = ImageDraw.Draw(im)
    d.ellipse((W*0.65,H*0.12,W*0.65+160,H*0.12+160), fill=(230,220,200))
    for layer,shade in enumerate([0.55,0.35,0.15]):
        pts=[(0,H)]; x=0
        while x<=W:
            pts.append((x, H*(0.45+0.15*layer) + rng.uniform(-120,60))); x+=rng.uniform(60,180)
        pts.append((W,H)); d.polygon(pts, fill=tuple(int(c*shade) for c in bot))
    im = im.filter(ImageFilter.GaussianBlur(1))
    im.save(f"{out}/test_pic_{k}.jpg", quality=92)
print("ok")
