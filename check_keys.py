import torch, os, glob, numpy as np

weights_dir = './weights'
files = sorted(glob.glob(os.path.join(weights_dir, '*.pt')))
ck = torch.load(files[0], map_location='cpu', weights_only=False)
print('Checkpoint keys:', list(ck.keys()))
