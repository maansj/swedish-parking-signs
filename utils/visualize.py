from PIL import ImageDraw
def draw_boxes_on_image(pil_img, boxes, labels=None):
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    for i,b in enumerate(boxes):
        x1,y1,x2,y2 = b
        draw.rectangle([x1,y1,x2,y2], outline='red', width=2)
        if labels:
            draw.text((x1,y1-10), labels[i], fill='red')
    return img
