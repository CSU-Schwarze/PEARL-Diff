"""Original benchmark observations and dataset layout."""
import hashlib
import random

import cv2
import h5py
import numpy as np
import torch


DATASETS = {
    "Pavia": "Dataset/phase1/pavia/Pavia-test.h5",
    "Chikusei": "Dataset/Chikusei_GT.h5",
    "Houston": "data/Houston.mat",
}
PATCHES = {"Pavia": (0, 1, 2, 3), "Chikusei": (1, 7, 17, 40, 47), "Houston": (1, 2, 3)}
SEED = 42
OBSERVATION = dict(kernel="anisotropic5", spectral="original", snrh=None, snrm=None)


def standard_kernel(kind):
    size = {'original':7, 'gaussian9':9, 'anisotropic9':9, 'box5':5}[kind]
    if kind == 'box5': return np.full((5,5),1/25,dtype=np.float32)
    x,y = np.meshgrid(np.arange(size)-(size-1)/2, np.arange(size)-(size-1)/2)
    if kind == 'anisotropic9':
        t=np.pi/4; u=x*np.cos(t)+y*np.sin(t); v=-x*np.sin(t)+y*np.cos(t)
        k=np.exp(-.5*((u/2)**2+v**2))
    else: k=np.exp(-(x*x+y*y)/8.)
    return (k/k.sum()).astype(np.float32)


def kernel_for(kind):
    if kind!='anisotropic5':return standard_kernel(kind)
    import numpy as np
    x,y=np.meshgrid(np.arange(5)-2,np.arange(5)-2)
    t=np.pi/4;u=x*np.cos(t)+y*np.sin(t);v=-x*np.sin(t)+y*np.cos(t)
    k=np.exp(-.5*((u/2)**2+v**2))
    k=(k/k.sum()).astype(np.float32)
    assert k.shape==(5,5) and np.isclose(k.sum(),1) and np.all(k>=0)
    return k


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def response_for(kind,c):
    if kind == 'original': indices=[0,int(c/3),int(2*c/3),c-1]
    elif kind == 'shifted': indices=np.rint(np.linspace(.15,.85,4)*(c-1)).astype(int).tolist()
    elif kind == 'nonuniform': indices=np.rint(np.array([.10,.30,.55,.85])*(c-1)).astype(int).tolist()
    elif kind == 'narrow_alt': indices=np.rint(np.array([.20,.40,.65,.90])*(c-1)).astype(int).tolist()
    elif kind == 'broadband':
        u=np.linspace(0,1,c)
        r=np.exp(-.5*((u[None,:]-np.linspace(.15,.85,4)[:,None])/.06)**2)
        return (r/r.sum(1,keepdims=True)).astype(np.float32), None
    else: raise ValueError('Unknown spectral response: '+str(kind))
    assert len(set(indices))==4
    r=np.zeros((4,c),np.float32);r[np.arange(4),indices]=1
    return r,indices


def load_gt(data_root, name, idx):
    with h5py.File(data_root / DATASETS[name],'r') as f:
        if name!='Houston':
            a=np.clip(f['GT'][idx].astype(np.float32),0,1)
            return a, a.shape[-2:]
        # MATLAB v7.3 disk shape is [C,954,210]; native orientation retained.
        a=f['ori_data'][()].astype(np.float32)
    row=idx*256; valid_h=min(256,a.shape[1]-row);valid_w=a.shape[2]
    a=np.clip(a[:,row:row+valid_h,:],0,1)
    return np.pad(a,((0,0),(0,256-valid_h),(0,256-valid_w)),mode='reflect'),(valid_h,valid_w)


def observe(gt,cfg,seed,name,idx):
    k=kernel_for(cfg['kernel']);r,bands=response_for(cfg['spectral'],gt.shape[0])
    hwc=gt.transpose(1,2,0)
    if cfg['kernel']=='original': blurred=cv2.GaussianBlur(hwc,(7,7),2)
    else: blurred=cv2.filter2D(hwc,-1,k,borderType=cv2.BORDER_DEFAULT)
    lr=cv2.resize(blurred,(gt.shape[2]//4,gt.shape[1]//4),interpolation=cv2.INTER_CUBIC).transpose(2,0,1)
    lr=np.clip(lr,0,1).astype(np.float32)
    ms=np.einsum('mc,chw->mhw',r,gt,optimize=True).astype(np.float32)
    noise_seed=seed+100000*list(DATASETS).index(name)+idx
    rng=np.random.default_rng(noise_seed)
    info={}
    for key,a,snr in [('hsi',lr,cfg['snrh']),('msi',ms,cfg['snrm'])]:
        if snr is not None:
            sigma=np.sqrt(np.mean(a.astype(np.float64)**2)/10**(snr/10))
            noise=(rng.standard_normal(a.shape)*sigma).astype(np.float32)
            info[key+'_sigma']=float(sigma)
            info[key+'_actual_snr']=float(10*np.log10(np.sum(a.astype(np.float64)**2)/np.sum(noise.astype(np.float64)**2)))
            a+=noise
    # No clipping or renormalization after adding noise.
    return lr,ms,k,r,dict(info,bands=bands,noise_seed=noise_seed,input_sha256=digest(np.concatenate([lr.ravel(),ms.ravel()])))


def seed_all(seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
    torch.backends.cudnn.deterministic=True
