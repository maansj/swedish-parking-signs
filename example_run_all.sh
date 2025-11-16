# Example sequence (bash)
# 1) Train segmentation
python segmentation/train.py --data-root data --epochs 10 --batch-size 8 --save-dir checkpoints/seg
# 2) (Optional) create crops for classification
# 3) Train classification (requires crops organized in folders)
python classification/train.py --crops-dir data/crops --classes E2,P,NoStop --epochs 10 --batch-size 16 --save-dir checkpoints/cls
# 4) End-to-end inference
python inference/full_pipeline.py --seg-checkpoint checkpoints/seg/best.pth --cls-checkpoint checkpoints/cls/best.pth --classes E2,P,NoStop --input data/images --masks data/masks --output outputs --device cpu
