import sys 
import os 
from copy import deepcopy 
from typing import Tuple, Dict, List, Union, Optional, Any, Self
import time
from tqdm import tqdm

import numpy as np 
import torch 
from torch import nn 
from torch.nn import functional as F 

from .utils import (
    get_lr_dims, 
    get_strided_perm, 
    get_strided_idx
)

from utils.hadamard_utils import get_hadK, random_hadamard_matrix

class MonarchMatrix(nn.Module): 
    def __init__(self, 
                 size: int): 
        """
        size: Dimension of matrix (int x int)
            - int
        """
        super(MonarchMatrix, self).__init__() 
        self.size = size 
        self.l, self.r = self.get_lr_dims(self.size)
        # self.L = nn.Parameter(torch.stack([torch.randn((self.l, self.l))/np.sqrt(size) for _ in range(self.r)], dim=0))
        # self.R = nn.Parameter(torch.stack([torch.randn((self.r, self.r))/np.sqrt(size) for _ in range(self.l)], dim=0))
        self.L = nn.Parameter(torch.stack([torch.eye(self.l) + 0.05 * torch.randn((self.l, self.l))/np.sqrt(size) for _ in range(self.r)], dim=0))
        self.R = nn.Parameter(torch.stack([torch.eye(self.r) + 0.05 * torch.randn((self.r, self.r))/np.sqrt(size) for _ in range(self.l)], dim=0))
        # self.L = nn.Parameter(torch.stack([torch.eye(self.l) for _ in range(self.r)], dim=0))
        # self.R = nn.Parameter(torch.stack([torch.eye(self.r) for _ in range(self.l)], dim=0))
        # self.L = nn.Parameter(torch.stack([random_hadamard_matrix(self.l, "cuda")  for _ in range(self.r)], dim=0))
        # self.R = nn.Parameter(torch.stack([random_hadamard_matrix(self.r, "cuda")  for _ in range(self.l)], dim=0))
        self.P = self.get_strided_perm(self.l, self.r) 
        self.perm_row_idx = torch.tensor(get_strided_idx(self.l, self.r), dtype=torch.int32)
        self.shape = self.P.shape

    def get_lr_dims(self, size: int): 
        return get_lr_dims(size)
    
    def get_strided_perm(self, l, r) -> torch.Tensor: 
        return get_strided_perm(l, r)

    def __matmul__(self, other): 
        """
        other: [..., n, p]
        """
        p = other.shape[-1]
        if isinstance(other, torch.Tensor): 
            X = torch.stack([other[..., j*self.r:(j+1)*self.r, :] for j in range(self.l)], dim=-3) #[..., l, r, p]
            X = self.bd_matmul(self.R, X) 
            X = X.transpose(dim0=-2, dim1=-3)
            X = self.bd_matmul(self.L, X)
            X = X.transpose(dim0=-2, dim1=-3)
            # print("matmul")
            reshape_dims = (*X.shape[:-3], self.l*self.r, p) if len(X.shape) > 3 else (self.l * self.r, p)
            return X.reshape(reshape_dims)
        return NotImplemented

    def __rmatmul__(self, other): 
        """
        other: [..., p, n]
        """
        p = other.shape[-2]
        if isinstance(other, torch.Tensor): 
            X = other.transpose(-1, -2)
            X = torch.stack([X[..., i*self.r:(i+1)*self.r, :] for i in range(self.l)], dim=-3) #[..., r, p, l]
            X = X.transpose(dim0=-2, dim1=-3).transpose(-1, -2)
            X = self.bd_rmatmul(X, self.L)
            X = X.transpose(dim0=-1, dim1=-3)
            X = self.bd_rmatmul(X, self.R)
            # print("rmatmul")
            permute_dims = [-2, -3, -1]
            if X.ndim > 3: 
                extras = X.ndim - 3
                permute_dims = list(range(extras)) + permute_dims
            X = X.permute(permute_dims)
            reshape_dims = (*X.shape[:-3], p, self.l * self.r) if len(X.shape) > 3 else (p, self.l * self.r)
            return X.reshape(reshape_dims)
            
        return NotImplemented

    
    def bd_matmul(self, B, x, coalesced=False) -> torch.Tensor:
        """
        block diagonal matmul
        B is a [m, b, b] matrix
        x is a [m, b, p] vector
        """ 
        m = len(B)
        b = B[0].shape[-1]
        p = x.shape[-1]

        if coalesced: 
            B = [B[i] for i in range(m)]
            Bd = torch.block_diag(*B) 
            reshape_dims = (x.shape[:-3], m*b, p) if len(x.shape) > 3 else (m*b, p)
            xd = x.reshape(reshape_dims)
            xd = torch.matmul(Bd , xd)
            return torch.stack([xd[..., j*b:(j+1)*b, :] for j in range(m)])

        mul = B @ x
        return mul

    def bd_rmatmul(self, x, B, coalesced=False):
        """
        block diagonal matmul
        B is a [m, b, b] matrix
        x is a [m, p, b] vector
        """ 
        m = len(B)
        b = B[0].shape[-1]
        p = x.shape[-2]

        if coalesced: 
            B = [B[i] for i in range(m)]
            Bd = torch.block_diag(*B) 
            reshape_dims = (x.shape[:-3], p, m*b) if len(x.shape) > 3 else (p, m*b)
            xd = x.permute(-2,-3,-1).reshape(reshape_dims)
            xd = torch.matmul(xd, Bd)
            return torch.stack([xd[..., :, j*b:(j+1)*b] for j in range(m)])

        mul = x @ B
        return mul
    
    def fuse(self) -> torch.Tensor: 
        R_sub = [self.R[i] for i in range(self.l)]
        R = torch.block_diag(*R_sub) 
        L_sub = [self.L[j] for j in range(self.r)]
        L = torch.block_diag(*L_sub) 
        return self.P.T @ L @ self.P @ R
        # return self.P.T

    def fuse_inv(self) -> torch.Tensor: 
        """
        slow inverse, then fuse
        """
        R_sub = [self.R[i] for i in range(self.l)]
        R = torch.block_diag(*R_sub) 
        L_sub = [self.L[j] for j in range(self.r)]
        L = torch.block_diag(*L_sub) 

        return torch.linalg.solve(R, torch.eye(self.size, device=R.device, dtype=R.dtype)) @ \
            self.P.T @ \
            torch.linalg.solve(L, torch.eye(self.size, device=L.device, dtype=L.dtype)) @ \
            self.P


    def inv(self) -> torch.Tensor: 
        """
        fast inverse
        """
        inv1 = self.bd_matmul(
            torch.linalg.inv(self.R), 
            torch.stack([self.P.T[j*self.r:(j+1)*self.r] for j in range(self.l)], dim=0)
        ).reshape(self.size, self.size )
        
        inv2 = self.bd_matmul(
            torch.linalg.inv(self.L), 
            torch.stack([self.P[j*self.l:(j+1)*self.l] for j in range(self.r)], dim=0)
        ).reshape(self.size, self.size)
        return inv1 @ inv2

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func is torch.matmul or func is torch.mm:
            # print("Intercepted torch.matmul!")
            if isinstance(args[0], torch.Tensor): 
                return args[1].__rmatmul__(args[0])
            elif isinstance(args[1], torch.Tensor): 
                return args[0].__matmul__(args[1])
        if func is torch.Tensor.matmul:
            assert isinstance(args[0], torch.Tensor) 
            assert isinstance(args[1], MonarchMatrix)
            return args[1].__rmatmul__(args[0])
        
        if func is torch.linalg.inv: 
            assert isinstance(args[0], MonarchMatrix)
            return args[0].inv() 
        
        return NotImplemented


    def to(self, device): 
        super().to(device)
    #     self.R = self.R.to(device)
    #     self.L = self.L.to(device)
        self.P = self.P.to(device)
        if not isinstance(device, torch.dtype):
            self.perm_row_idx = self.perm_row_idx.to(device)
        return self







def test_matmul(dim1, dim2, iters, device, dtype):  

    K = torch.randn(dim1, dim1).to(device).to(dtype)
    W = MonarchMatrix(dim1).to(device).to(dtype)
    X = torch.randn(dim1, dim1).to(device).to(dtype)

    b = W.R.shape[-1]
    m = len(W.R)
    X1 = torch.randn(dim1, dim2).to(device).to(dtype)
    X1 = torch.stack([X1[j*b:(j+1)*b] for j in range(m)], dim=0)
    
    b = W.L.shape[-1]
    m = len(W.L)
    X2 = torch.randn(dim2, dim1).to(device).to(dtype)
    X2 = torch.stack([X2[:, j*b:(j+1)*b] for j in range(m)], dim=0)

    t0 = time.time_ns()
    for i in tqdm(range(iters), desc=f"Monarch Matrix Multiply {dim1} x {dim1}"):
        y = W @ X
    t1 = time.time_ns()
    time_per_iter_M  = (t1 - t0)/1e9 / iters

    t0 = time.time_ns()
    for i in tqdm(range(iters), desc=f"Dense Matrix Multiply {dim1} x {dim1}"):
        y = torch.mm(X, K)
    t1 = time.time_ns()
    time_per_iter_D  = (t1 - t0)/1e9 / iters
    print(f"Monarch matmul is {time_per_iter_D / time_per_iter_M} times faster than Dense matmul")



    print(f"Matmul error (Full-size vs Optimized), W @ X, where X is {dim1} x {dim2}:", (W.bd_matmul(W.R, X1, coalesced=True) - W.bd_matmul(W.R, X1)).abs().mean().item())
    print(f"Matmul error (Full-size vs Optimized), X @ W, where X is {dim2} x {dim1}:", (W.bd_rmatmul(X2, W.L, coalesced=True) - W.bd_rmatmul(X2, W.L)).abs().mean().item())
    pass
        


def test_fuse_matrix(problem_size, device, dtype):

    W = MonarchMatrix(problem_size).to(dtype).to(device)
    W_f = W.fuse() 

    X = torch.randn((problem_size, problem_size), dtype=dtype, device=device) 

    print(f"Matrix Fuse (forward) with size {problem_size}:", (W_f @ X -  W @ X ).abs().mean().item())
    print(f"Matrix Fuse (reverse) with size {problem_size}:", (X.T @ W_f - X.T @ W).abs().mean().item())

def test_matrix_inversion(dim1, iters, device, dtype):

    W = MonarchMatrix(dim1).to(device).to(dtype)
    K = torch.randn(dim1, dim1).to(device).to(dtype)
    W_f = W.fuse() 

    print("Inversion error (fuse_inv):", (W_f @ W.fuse_inv() - torch.eye(dim1, device=device, dtype=dtype)).abs().mean().item())
    print("Inversion error (fast invert):", (W_f @ W.inv() - torch.eye(dim1, device=device, dtype=dtype)).abs().mean().item())

    t0 = time.time_ns()
    for i in tqdm(range(iters)) :
        y = W.inv()
    t1 = time.time_ns()
    time_per_iter_fast  = (t1 - t0)/1e9 / iters

    t0 = time.time_ns()
    for i in tqdm(range(iters)):
        y = torch.linalg.inv(K)
    t1 = time.time_ns()
    time_per_iter_slow = (t1 - t0)/1e9 / iters

    print(f"Monarch inversion is {time_per_iter_slow/time_per_iter_fast} times faster than Dense inversion, problem size = {dim1}")



def test_broadcasting(problem_size, 
                      additional_dims, 
                      device, 
                      dtype): 

    X = torch.randn((problem_size, problem_size), device=device, dtype=dtype) + torch.zeros((*additional_dims, 1, 1), device=device, dtype=dtype)
    W = MonarchMatrix(problem_size).to(device).to(dtype)

    W_f = W.fuse() 

    print(f"Broadcasting error with X.shape = {(*additional_dims, problem_size, problem_size)}:", (W_f @ X - W @ X).abs().mean().item())
    print(f"Broadcasting error with X.shape = {(*additional_dims, problem_size, problem_size)}:", (X @ W_f - X @ W).abs().mean().item())


if __name__ == "__main__": 
    pass

    import debugpy

    debugpy.listen(("0.0.0.0", 5679))
    print("Waiting for debugger...")
    debugpy.wait_for_client() # Script pauses here until attached
    print("Attached!")

    # torch.backends.cuda.matmul.allow_tf32 = True


    ###### MATRIX MULTIPLY ######

    # test_matmul(dim1=8192, 
    #             dim2=2048, 
    #             iters=1000, 
    #             device="cuda", 
    #             dtype=torch.bfloat16)


    # dtype = torch.float32
    # device = "cpu"

    # X = torch.arange(9, dtype=dtype, device=device)[None, None, :]
    # W = MonarchMatrix(9).to(dtype).to(device)

    # X @ W
    # pass

    ###### FUSED MATRIX ######


    # test_fuse_matrix(problem_size=8192, 
    #                  device="cuda", 
    #                  dtype=torch.float64)
    

    ###### MATRIX INVERSION ######


    # test_matrix_inversion(dim1=8192, 
    #                       iters=200, 
    #                       device="cuda", 
    #                       dtype=torch.float32)


    ###### BROADCASTING ######
    
    # test_broadcasting(problem_size=256, 
    #                   additional_dims=(3, 4, 5), 
    #                   device="cpu", 
    #                   dtype=torch.float32)


    import matplotlib.pyplot as plt


    M = MonarchMatrix(4096)
    M.L = nn.Parameter(torch.load("/home/zonglin1/scratch/runs/monarch-llama-3-8b-rotations/R.bin", map_location=torch.device('cpu'))["R1.L"].to(torch.float32))
    M.R = nn.Parameter(torch.load("/home/zonglin1/scratch/runs/monarch-llama-3-8b-rotations/R.bin", map_location=torch.device('cpu'))["R1.R"].to(torch.float32))
    M = M.to(torch.float64)

    M2 = MonarchMatrix(128) 
    M2.L = nn.Parameter(torch.load("/home/zonglin1/scratch/runs/monarch-llama-3-8b-rotations/R.bin", map_location=torch.device('cpu'))["model.layers.0.self_attn.R2.L"].to(torch.float32))
    M2.R = nn.Parameter(torch.load("/home/zonglin1/scratch/runs/monarch-llama-3-8b-rotations/R.bin", map_location=torch.device('cpu'))["model.layers.0.self_attn.R2.R"].to(torch.float32))
    M2 = M2.to(torch.float64)
    pass

    U, S, Vt = torch.linalg.svd(M.fuse())
    S1 = S.detach().numpy() 
    U, S, Vt = torch.linalg.svd(torch.eye(4096) + 0.05 * torch.randn((4096, 4096))/np.sqrt(4096))
    S1i = S.detach().numpy()

    fig = plt.figure(figsize=(8, 6))    
    plt.bar(np.arange(4096), S1, width=1)
    plt.bar(np.arange(4096), S1i, width=1)
    plt.savefig("R1.png", dpi=300)


    U, S, Vt = torch.linalg.svd(M2.fuse())
    S2 = S.detach().numpy()
    U, S, Vt = torch.linalg.svd(torch.eye(128) + 0.05 * torch.randn((128, 128))/np.sqrt(128))
    S2i = S.detach().numpy()

    fig = plt.figure(figsize=(8, 6))    
    plt.bar(np.arange(128), S2, width=1)
    plt.bar(np.arange(128), S2i, width=1)
    plt.savefig("R2.png", dpi=300)