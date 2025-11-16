# Given segmentation masks and list of detected boxes, group signs vertically into stacks
# For simplicity, basic heuristics: group by x-center proximity and sort by y (top->bottom)
import numpy as np

def group_boxes_into_stacks(boxes, x_thresh=50):
    # boxes: list of dicts with keys: 'box'=[x1,y1,x2,y2], 'class' (main/supp)
    # return list of stacks: each is list of indices into boxes
    centers = [((b['box'][0]+b['box'][2])/2, (b['box'][1]+b['box'][3])/2) for b in boxes]
    used = set()
    stacks = []
    for i,c in enumerate(centers):
        if i in used: continue
        stack = [i]
        used.add(i)
        for j,d in enumerate(centers):
            if j in used: continue
            if abs(c[0]-d[0]) <= x_thresh:
                stack.append(j); used.add(j)
        # sort stack by y (top to bottom)
        stack = sorted(stack, key=lambda idx: centers[idx][1])
        stacks.append(stack)
    return stacks
