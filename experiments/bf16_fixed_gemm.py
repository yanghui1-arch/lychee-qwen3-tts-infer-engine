"""Bounded exact-shape BF16 GEMM diagnostic. Prepacked W[K,N], no quantization."""
import torch,triton,triton.language as tl
@triton.jit
def mm(X,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
 i=tl.program_id(0)*BM+tl.arange(0,BM);j=tl.program_id(1)*BN+tl.arange(0,BN);rk=tl.arange(0,BK)
 acc=tl.zeros((BM,BN),dtype=tl.float32)
 for k in range(tl.cdiv(K,BK)):
  t=k*BK+rk
  a=tl.load(X+i[:,None]*K+t[None,:],mask=(i[:,None]<M)&(t[None,:]<K),other=0)
  b=tl.load(W+t[:,None]*N+j[None,:],mask=(t[:,None]<K)&(j[None,:]<N),other=0)
  acc+=tl.dot(a,b)
 tl.store(Y+i[:,None]*N+j[None,:],acc,mask=(i[:,None]<M)&(j[None,:]<N))
def run(x,wt,config):
 m,k=x.shape;n=wt.shape[1];bm,bn,bk,nw,ns=config
 y=torch.empty((m,n),dtype=x.dtype,device=x.device)
 mm[(triton.cdiv(m,bm),triton.cdiv(n,bn))](x,wt,y,m,n,k,bm,bn,bk,num_warps=nw,num_stages=ns)
 return y
