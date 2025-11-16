import argparse, os, torch, numpy as np
from segmentation.model import UNet
from utils.helpers import pad_image_to, ids_to_mask_rgb
from PIL import Image
from tqdm import tqdm

def predict_and_save(model_path, input_dir, output_dir, target_size=(640,480), device='cpu'):
    device = torch.device(device)
    ckpt = torch.load(model_path, map_location=device)
    model = UNet(n_channels=3, n_classes=3)
    model.load_state_dict(ckpt['model_state'])
    model.to(device); model.eval()
    os.makedirs(output_dir, exist_ok=True)
    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg','.png'))])
    for f in tqdm(files):
        img = Image.open(os.path.join(input_dir, f)).convert('RGB')
        orig_w, orig_h = img.size
        img_p = pad_image_to(img, target_size[0], target_size[1], fill=0)
        arr = (np.array(img_p).astype('float32')/255.0).transpose(2,0,1)
        import torch as _t
        tensor = _t.from_numpy(arr).unsqueeze(0).float().to(device)
        with torch.no_grad():
            logits = model(tensor)
            pred = torch.argmax(torch.softmax(logits, dim=1), dim=1).squeeze(0).cpu().numpy().astype('uint8')
        pred_cropped = pred[:orig_h, :orig_w]
        out = ids_to_mask_rgb(pred_cropped)
        out.save(os.path.join(output_dir, f.replace('.jpg','_mask.png')))
    print('Done.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    predict_and_save(args.model, args.input, args.output, device=args.device)
