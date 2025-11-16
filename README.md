# Swedish Parking Signs — End-to-end system (Segmentation → Classification → OCR → Rule Engine)

This repository implements a complete pipeline to go from street images to **structured parking rules**
for Swedish parking signs. It includes:

- Segmentation (U-Net) to detect sign regions (blue/red/white masks)
- Cropping logic to extract individual signs and supplement plates
- Classification (ResNet50) for main sign types
- OCR wrapper (EasyOCR) for reading time/permit plates and arrows
- Stack parser & rule interpreter to combine main + supplements into structured rules
- End-to-end inference script

## Expected dataset layout
Place your dataset under `data/`:

```
data/
  images/      # full street images (abc123.jpg)
  masks/       # segmentation masks named abc123_training.jpg (blue/red/white)
  crops/       # optional pre-extracted sign crops (class folders)
```

## Quickstart
1. Create a virtual env and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Train segmentation (example):
   ```bash
   python segmentation/train.py --data-root data --epochs 20 --batch-size 8 --save-dir checkpoints/seg
   ```
3. Train classification (requires crops of signs with labels):
   ```bash
   python classification/train.py --data-root data --epochs 20 --batch-size 16 --save-dir checkpoints/cls
   ```
4. Run end-to-end inference:
   ```bash
   python inference/full_pipeline.py --seg-checkpoint checkpoints/seg/best.pth --cls-checkpoint checkpoints/cls/best.pth --input data/images --masks data/masks --output outputs
   ```

## Notes
- The code focuses on modularity and clarity. Expect to adapt hyperparameters and augmentations.
- OCR uses EasyOCR; for better performance on small text consider PaddleOCR.
- The rule interpreter includes common Swedish sign concepts but must be extended for full legal completeness.

