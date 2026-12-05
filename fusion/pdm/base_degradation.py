import torch as torch
import torch.nn as nn
import numpy as np
from torch.nn import Parameter
import torch.nn.functional as nF
import torch.optim as optim

class DegradationParameters(nn.Module):
    # 新增 C_msi 参数，代表多光谱图像的通道数
    def __init__(self, ks, B, C_msi=1):
        super(DegradationParameters, self).__init__()
        self.kernel = Parameter(torch.ones((ks*ks), dtype=torch.float32))
        # 光谱响应函数升级为矩阵 [C_msi, B]
        self.R = Parameter(torch.ones((C_msi, B), dtype=torch.float32)) 
        self.ks = ks
        self.C_msi = C_msi

    def forward(self):
        # 空间模糊核 softmax 保障物理意义 (总和为1)
        k = nF.softmax(self.kernel, dim=0).reshape(self.ks, self.ks)
        # 光谱响应矩阵在 HSI 波段维度上 softmax
        r = nF.softmax(self.R, dim=1) 
        return k, r
    
class BaseDegradationEstimator:
    def __init__(self, ms, pan, ks):
        self.device = torch.device("cuda")
        # pan 这里实际存的是你的 HRMSI
        self.pan = pan.to(self.device)
        self.ms = ms.to(self.device)
        
        # 动态获取 MSI 和 HSI 的通道数
        _, self.C_msi, _, _ = self.pan.shape
        _, self.C, _, _ = self.ms.shape
        self.ks = ks

    def fit(self, scale_factor=1/4, ite=15000):
        # 传入 C_msi
        para = DegradationParameters(self.ks, self.C, self.C_msi).cuda()
        scale = int(1/scale_factor)

        para.train()
        optimizer = optim.SGD(para.parameters(), lr=500)
        
        for ii in range(ite):
            kernel, R = para()

            # 将单通道 kernel 复制为多通道，使用分组卷积 (Depthwise Conv)
            # shape: [C_msi, 1, ks, ks]
            kernel_multi = kernel.unsqueeze(0).unsqueeze(0).repeat(self.C_msi, 1, 1, 1)
            
            pd = int((self.ks - 1)/2) 
            # groups=self.C_msi 确保每个通道独立进行空间模糊
            blurpan = nF.conv2d(self.pan, kernel_multi, None, (1, 1), (pd, pd), groups=self.C_msi)
            blurpan = blurpan[:, :, ::scale, ::scale]

            # MSI 的光谱下采样：利用爱因斯坦求和约定进行矩阵乘法
            # self.ms: [B, C, H, W], R: [C_msi, C] -> 输出 pms: [B, C_msi, H, W]
            pms = torch.einsum('b c h w, m c -> b m h w', self.ms, R)

            optimizer.zero_grad()
            loss = nF.mse_loss(blurpan, pms)
            loss.backward()
            optimizer.step()
            
            if ii % 500 == 0:
                print(f"Iter: [{ii+1:4d}] -- Loss: {loss.item():.3e}")
        
        print(f"Iter: [{ii+1:4d}] -- Loss: {loss.item():.3e}")
        R = R.detach().cpu()
        kernel = kernel.detach().cpu() # 返回单通道的 2D 模糊核
        return kernel, R