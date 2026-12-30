import random 
import os
import itertools
import time
import sys
import math
import numpy as np

result=""
currinput = ""
num_row = 0
num_col = 0
num_nonzero = 0

def filter(l,j) :
  i1 = l.index('i1')
  k1 = l.index('k1')
  j1 = l.index('j1')
  i0 = l.index('i0')
  k0 = l.index('k0')
  j0 = l.index('j0')

  if j<8 : 
    lastj = j1==4 and j0==5
  else :
    lastj = j0==5

  return (i1<i0) and (k1<k0) and (j1<j0) and lastj and (j1>i1)

if __name__ == '__main__':
  waco_prefix = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # deeptuner/systems/waco
  dataset_path = os.path.join(waco_prefix, "dataset")
  config_path = os.path.join(waco_prefix, "schedules")
    
  # Create schedules directory if it doesn't exist
  os.makedirs(config_path, exist_ok=True)
  
  # Read matrix list
  matrix_list_file = os.path.join(dataset_path, "matrix_list.txt")
  with open(matrix_list_file) as f:
    lines = f.read().splitlines()

  print(f"Generating schedules for {len(lines)} matrices...")
  print(f"Dataset path: {dataset_path}")
  print(f"Config path: {config_path}")

  for idx, mtx in enumerate(lines):
    print(f"Processing matrix {idx+1}/{len(lines)}: {mtx}")
    
    # Read matrix header to get dimensions
    csr_file = os.path.join(dataset_path, f"{mtx}.csr")
    if not os.path.exists(csr_file):
      print(f"Warning: Matrix file {csr_file} not found, skipping...")
      continue
      
    csr = np.fromfile(csr_file, count=3, dtype='<i4')
    num_row, num_col, num_nonzero = csr[0], csr[1], csr[2]
    
    print(f"  Matrix dimensions: {num_row}x{num_col}, nnz: {num_nonzero}")

    cfgs = set()
    cfg = {}
    
    # Generate first 32 schedules (more constrained)
    while (len(cfgs) < 32):
      cfg['isplit'] = random.choice([1,2,4,8,16,32])
      cfg['ksplit'] = random.choice([1,2,4,8,16,32])
      cfg['jsplit'] = random.choice([1<<p for p in range(int(math.log(256,2)))])
      cfg['rankorder'] = ['i1','k1','j1','i0','k0','j0']
      cfg['i1f'] = random.choice([0,1])
      cfg['i0f'] = 1
      cfg['k1f'] = 0
      cfg['k0f'] = 1
      cfg['paridx'] = random.choice(['i1'])
      cfg['parnum'] = random.choice([48])
      cfg['parchunk'] = random.choice([1<<p for p in range(9)])
      
      isplit, ksplit, jsplit = cfg['isplit'], cfg['ksplit'], cfg['jsplit']
      rankorder = " ".join(cfg['rankorder'])
      i1f, i0f, k1f, k0f = cfg['i1f'], cfg['i0f'], cfg['k1f'], cfg['k0f']
      paridx, parnum, parchunk = cfg['paridx'], cfg['parnum'], cfg['parchunk']
      
      cfgs.add(f"{isplit} {ksplit} {jsplit} {rankorder} {i1f} {i0f} {k1f} {k0f} {paridx} {parnum} {parchunk}\n")

    # Generate additional schedules (more varied)
    while (len(cfgs) < 100):
      cfg['isplit'] = random.choice([1,2,4,8,16,32])
      cfg['ksplit'] = random.choice([1,2,4,8,16,32])
      cfg['jsplit'] = random.choice([1<<p for p in range(int(math.log(256,2)))])
      cfg['rankorder'] = random.choice([p for p in list(itertools.permutations(['i1','i0','k1','k0','j1','j0'])) if filter(p,cfg['jsplit'])])
      cfg['i1f'] = random.choice([0,1])
      cfg['i0f'] = random.choice([0,1])
      cfg['k1f'] = random.choice([0,1])
      cfg['k0f'] = random.choice([0,1])
      cfg['paridx'] = random.choice(['i1'])
      cfg['parnum'] = random.choice([48])
      cfg['parchunk'] = random.choice([1<<p for p in range(9)])
      
      isplit, ksplit, jsplit = cfg['isplit'], cfg['ksplit'], cfg['jsplit']
      rankorder = " ".join(cfg['rankorder'])
      i1f, i0f, k1f, k0f = cfg['i1f'], cfg['i0f'], cfg['k1f'], cfg['k0f']
      paridx, parnum, parchunk = cfg['paridx'], cfg['parnum'], cfg['parchunk']
      
      cfgs.add(f"{isplit} {ksplit} {jsplit} {rankorder} {i1f} {i0f} {k1f} {k0f} {paridx} {parnum} {parchunk}\n")
    
    # Write schedules to config file
    config_file = os.path.join(config_path, f"{mtx}.txt")
    with open(config_file, 'w') as f:
      for sched in cfgs:
        f.write(sched)
    
    print(f"  Generated {len(cfgs)} schedules -> {config_file}")

  print("Schedule generation completed!")
