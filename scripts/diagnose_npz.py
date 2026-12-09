import numpy as np
import collections

d = np.load('data/processed/dynamic/isl_dynamic_53class.npz', allow_pickle=True)
X = d['X']
y = d['y']
splits = d['splits']
classes = list(d['classes'])

print('=== NPZ DIAGNOSTICS ===')
print(f'X shape  : {X.shape}')
print(f'X dtype  : {X.dtype}')
print(f'y dtype  : {y.dtype}')
print(f'y range  : {y.min()} to {y.max()}')
print()

nan_count = int(np.isnan(X).sum())
inf_count = int(np.isinf(X).sum())
print(f'NaN in X : {nan_count}')
print(f'Inf in X : {inf_count}')
print(f'X min    : {X.min():.4f}')
print(f'X max    : {X.max():.4f}')
print(f'X mean   : {X.mean():.4f}')
print()

print(f'splits sample: {repr(splits[0])}')
print(f'splits type  : {type(splits[0])}')
unique_splits = set(str(s) for s in splits)
print(f'splits values: {unique_splits}')
print()

# Check train mask
train_mask = splits == 'train'
val_mask   = splits == 'val'
test_mask  = splits == 'test'
print(f'train mask sum: {train_mask.sum()}')
print(f'val   mask sum: {val_mask.sum()}')
print(f'test  mask sum: {test_mask.sum()}')
print(f'unmasked       : {len(splits) - train_mask.sum() - val_mask.sum() - test_mask.sum()}')
print()

# Check y values match valid class indices
print(f'num classes in label map: {len(classes)}')
print(f'unique y values: {sorted(set(y.tolist()))}')
print()

# Check if X sequences look reasonable
print('Sample X[0] first frame, first 10 features:')
print(X[0, 0, :10])
print()
print('Sample X[0] hand presence flags (should be 0 or 1):')
print('right hand flag index 146:', X[0, :, 146])
