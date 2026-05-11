import sys 
import os 
from typing import Union, Tuple, List, Dict, Any, Optional
from copy import deepcopy 

import numpy as np
import torch 
from torch.nn import functional as F 


def get_factors(val: int): 
    upper = int(np.ceil(np.sqrt(val)))
    candidates = torch.arange(1, upper+1)
    unrounded = (val / candidates)
    mask = torch.isclose(torch.abs(unrounded - torch.round(unrounded)), torch.zeros_like(unrounded))
    return torch.masked_select(candidates, mask)

def get_lr_dims(size: int): 
    l = np.sqrt(size) 
    if l == int(l): 
        return int(l), int(l) 
    factors = get_factors(size) 
    return int(factors[-1]), int(size/factors[-1])

def get_strided_idx(l, r): 
    """
    l, r: left and right block sizes of respective matrices.
        - For example, L matrix will have r blocks, each of size l
    returns: idx -- the row index of 1's.
    """
    idx = []
    for i in range(r):
        for j in range(l):  
            idx.append(j * r + i )
    return idx

def get_strided_perm(l, r): 
    """
    l, r: left and right block sizes of respective matrices.
        - For example, L matrix will have r blocks, each of size l
    """
    idx = get_strided_idx(l, r)
    P = torch.zeros(l*r, l*r) 
    col_idx = torch.arange(l*r)     
    P[col_idx, idx] = 1 
    return P



if __name__ == "__main__": 
    print(get_lr_dims(4096))
    print(get_lr_dims(128))
    print(get_lr_dims(220))
    l, r = get_lr_dims(4096)
    print(l, r) 
    print(get_strided_perm(l, r).shape)