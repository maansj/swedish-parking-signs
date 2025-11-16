import easyocr
import numpy as np
from PIL import Image

READER = None
def get_reader(lang_list=['en']):
    global READER
    if READER is None:
        READER = easyocr.Reader(lang_list, gpu=False)
    return READER

def ocr_image(pil_img, langs=['en']):
    reader = get_reader(langs)
    arr = np.array(pil_img.convert('RGB'))
    results = reader.readtext(arr)
    # results: list of (bbox, text, conf)
    texts = [r[1] for r in results]
    confs = [r[2] for r in results]
    return texts, confs, results
