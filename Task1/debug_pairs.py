# debug_pairs.py
import os
files = [f for f in os.listdir('task1_input') if f.lower().endswith(('.jpg','.jpeg','.png'))]
pairs = {}
for f in files:
    name_no_ext = os.path.splitext(f)[0]
    if name_no_ext.endswith('_T') or name_no_ext.endswith('_t'):
        base = name_no_ext[:-2]; pairs.setdefault(base, {})['T'] = f
    elif name_no_ext.endswith('_Z') or name_no_ext.endswith('_z'):
        base = name_no_ext[:-2]; pairs.setdefault(base, {})['Z'] = f

print('files detected:', sorted(files))
print('pairs map:')
for k in sorted(pairs):
    print(k, pairs[k])
print('valid pairs found:', [k for k, v in pairs.items() if 'T' in v and 'Z' in v])
