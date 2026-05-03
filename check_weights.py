import torch, os, glob
weights_dir = './weights'
files = sorted(glob.glob(os.path.join(weights_dir, '*.pt')))
print(f'Found {len(files)} weight files')
for f in files:
    ck = torch.load(f, map_location='cpu', weights_only=False)
    print(f'{os.path.basename(f)}: threshold={ck.get("threshold", "NOT SAVED")} metrics={ck.get("metrics", {}).get("f1_binary", "N/A")}')
