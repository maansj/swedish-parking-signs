import argparse, os, torch, numpy as np
from classification.model import get_resnet50
from PIL import Image
def predict(model_path, input_dir, output_file, device='cpu', classes=None):
    ckpt = torch.load(model_path, map_location=device)
    if classes is None:
        classes = ckpt.get('classes', None)
    model = get_resnet50(len(classes), pretrained=False)
    model.load_state_dict(ckpt['model_state'])
    model.to(device); model.eval()
    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg','.png'))])
    out = []
    import torch as _t
    for f in files:
        img = Image.open(os.path.join(input_dir,f)).convert('RGB').resize((224,224))
        arr = (np.array(img).astype('float32')/255.0).transpose(2,0,1)
        t = _t.from_numpy(arr).unsqueeze(0).float().to(device)
        with torch.no_grad():
            logits = model(t)
            pred = _t.argmax(logits, dim=1).item()
        out.append((f, classes[pred]))
    with open(output_file, 'w') as fh:
        for f,c in out:
            fh.write(f"{f},{c}\n")
    print('Wrote', output_file)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--classes', required=True, help='comma separated classes')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    predict(args.model, args.input, args.output, device=args.device, classes=args.classes.split(','))
