import os, torch, numpy as np
from PIL import Image
from torch.utils.data import Dataset
import random

class SignClassificationDataset(Dataset):
    def __init__(self, crops_dir, classes, transform=None, training=True):
        self.crops_dir = crops_dir
        self.classes = classes
        self.transform = transform
        self.training = training
        self.samples = []
        for i,c in enumerate(classes):
            d = os.path.join(crops_dir, c)
            if not os.path.exists(d): continue
            for f in os.listdir(d):
                if f.lower().endswith(('.jpg','.png')):
                    self.samples.append((os.path.join(d,f), i))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        p, label = self.samples[idx]
        img = Image.open(p).convert('RGB').resize((224,224))
        arr = (np.array(img).astype('float32')/255.0).transpose(2,0,1)
        tensor = torch.from_numpy(arr).float()
        return tensor, int(label), os.path.basename(p)
