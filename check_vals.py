import torch, os, glob

weights_dir = './weights'
files = sorted(glob.glob(os.path.join(weights_dir, '*.pt')))
ck = torch.load(files[0], map_location='cpu', weights_only=False)
print('threshold:', ck['threshold'])
print('metrics:', ck['metrics'])
print('best_epoch:', ck['best_epoch'])
print('a_scaler type:', type(ck['a_scaler']))
print('v_scaler type:', type(ck['v_scaler']))
