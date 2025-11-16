import os
from PIL import Image, ImageOps
from torch.utils.data import Dataset
import numpy as np
import torch
from utils.helpers import mask_rgb_to_ids, pad_image_to

class SegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, target_size=(640,480), training=True):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.images = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))])
        self.target_w, self.target_h = target_size
        self.training = training

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.images_dir, img_name)
        base = os.path.splitext(img_name)[0]
        mask_name = base + '_training.jpg'
        mask_path = os.path.join(self.masks_dir, mask_name)
        img = Image.open(img_path).convert('RGB')
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('RGB')
        else:
            mask = Image.new('RGB', img.size, (255,255,255))

        img = pad_image_to(img, self.target_w, self.target_h, fill=0)
        mask = pad_image_to(mask, self.target_w, self.target_h, fill=(255,255,255))

        img_arr = np.array(img).astype('float32')/255.0
        img_arr = img_arr.transpose(2,0,1)
        img_tensor = torch.from_numpy(img_arr).float()

        mask_ids = mask_rgb_to_ids(mask)
        mask_tensor = torch.from_numpy(mask_ids).long()
        return img_tensor, mask_tensor, img_name
