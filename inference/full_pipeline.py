import argparse, os, torch
from segmentation.predict import predict_and_save as seg_predict
from segmentation.model import UNet as SegUNet
from classification.model import get_resnet50
from utils.helpers import pad_image_to, mask_rgb_to_ids
from PIL import Image
import numpy as np
from ocr.ocr_utils import ocr_image
from rule_engine.stack_parser import group_boxes_into_stacks
from rule_engine.interpret import interpret_stack

# NOTE: This script is a high-level orchestration. It uses segmentation masks
# (produced by the segmentation model) to extract boxes, classify crops, OCR supplements, and produce rules.

def extract_boxes_from_mask(mask_ids):
    # mask_ids: HxW numpy array with class ids (0 bg, 1 blue, 2 red)
    # we will find connected components and return bounding boxes
    from skimage import measure
    boxes = []
    labels = measure.label(mask_ids>0, connectivity=2)
    props = measure.regionprops(labels)
    for p in props:
        minr, minc, maxr, maxc = p.bbox
        boxes.append({'box':[minc, minr, maxc, maxr], 'class': int(mask_ids[minr:maxr,minc:maxc].mean())})
    return boxes

def crop_image(img, box):
    x1,y1,x2,y2 = box
    return img.crop((x1,y1,x2,y2))

def load_seg_model(ckpt, device='cpu'):
    ck = torch.load(ckpt, map_location=device)
    model = SegUNet(n_channels=3, n_classes=3)
    model.load_state_dict(ck['model_state'])
    model.to(device); model.eval()
    return model

def load_cls_model(ckpt, classes, device='cpu'):
    ck = torch.load(ckpt, map_location=device)
    model = get_resnet50(len(classes), pretrained=False)
    model.load_state_dict(ck['model_state'])
    model.to(device); model.eval()
    return model

def run_pipeline(seg_ckpt, cls_ckpt, classes, input_dir, mask_dir, output_dir, device='cpu'):
    os.makedirs(output_dir, exist_ok=True)
    # load models
    seg = load_seg_model(seg_ckpt, device=device)
    cls = load_cls_model(cls_ckpt, classes, device=device)

    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg','.png'))])
    import torch as _t
    for f in files:
        img = Image.open(os.path.join(input_dir, f)).convert('RGB')
        w,h = img.size
        # run segmentation by using segmentation.predict functionality is simpler, but here we run forward
        from utils.helpers import pad_image_to, ids_to_mask_rgb, mask_rgb_to_ids
        img_p = pad_image_to(img, 640, 480, fill=0)
        arr = (np.array(img_p).astype('float32')/255.0).transpose(2,0,1)
        t = _t.from_numpy(arr).unsqueeze(0).float().to(device)
        with torch.no_grad():
            logits = seg(t)
            pred = _t.argmax(torch.softmax(logits, dim=1), dim=1).squeeze(0).cpu().numpy().astype('uint8')
        pred_crop = pred[:h, :w]
        # find boxes
        boxes = extract_boxes_from_mask(pred_crop)
        # crop boxes and classify/ocr
        items = []
        for b in boxes:
            crop = crop_image(img, b['box'])
            # classification
            crop_resized = crop.resize((224,224))
            arrc = (np.array(crop_resized).astype('float32')/255.0).transpose(2,0,1)
            tc = _t.from_numpy(arrc).unsqueeze(0).float().to(device)
            with torch.no_grad():
                logits = cls(tc)
                pred_cls = _t.argmax(logits, dim=1).item()
            # ocr attempt for supplements
            texts, confs, raw = ocr_image(crop)
            ocr_text = ' '.join(texts)
            items.append({'box':b['box'], 'class':b['class'], 'label':classes[pred_cls], 'ocr_text':ocr_text, 'type': 'main' if b['class']>0 else 'supp', 'role':'main' if b['class']>0 else 'supp'})
        # group stacks
        stacks = group_boxes_into_stacks(items)
        rules = []
        for stack in stacks:
            s_items = [items[i] for i in stack]
            rule = interpret_stack(s_items)
            rules.append(rule)
        outp = {'file': f, 'rules': rules}
        with open(os.path.join(output_dir, f.replace('.jpg','.json')), 'w') as fh:
            import json
            fh.write(json.dumps(outp, ensure_ascii=False, indent=2))
    print('Finished.')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seg-checkpoint', required=True)
    parser.add_argument('--cls-checkpoint', required=True)
    parser.add_argument('--classes', required=True, help='comma separated class names e.g. E2,P,NoStop')
    parser.add_argument('--input', required=True)
    parser.add_argument('--masks', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    run_pipeline(args.seg_checkpoint, args.cls_checkpoint, args.classes.split(','), args.input, args.masks, args.output, device=args.device)
