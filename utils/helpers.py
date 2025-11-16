from PIL import Image, ImageOps
import math
import numpy as np

def next_multiple(x, base=32):
    return int(math.ceil(x / base) * base)

def pad_image_to(img, target_w, target_h, fill=0):
    w,h = img.size
    pad_right = max(0, target_w - w)
    pad_bottom = max(0, target_h - h)
    return ImageOps.expand(img, border=(0,0,pad_right,pad_bottom), fill=fill)

# Color <-> class mapping used for masks
COLOR_TO_CLASS = {
    (255,255,255): 0, # background (white)
    (0,0,255): 1,     # blue - decree
    (255,0,0): 2      # red - prohibition
}
CLASS_TO_COLOR = {v:k for k,v in COLOR_TO_CLASS.items()}

def mask_rgb_to_ids(mask_pil):
    arr = np.array(mask_pil.convert('RGB'))
    h,w,_ = arr.shape
    out = np.zeros((h,w), dtype='uint8')
    for color, cid in COLOR_TO_CLASS.items():
        m = (arr[:,:,0]==color[0]) & (arr[:,:,1]==color[1]) & (arr[:,:,2]==color[2])
        out[m] = cid
    return out

def ids_to_mask_rgb(ids):
    h,w = ids.shape
    rgb = np.zeros((h,w,3), dtype='uint8')
    for cid, color in CLASS_TO_COLOR.items():
        rgb[ids==cid] = color
    return Image.fromarray(rgb)
