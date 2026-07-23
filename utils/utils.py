import os
import torch
import yaml
import cv2
import argparse

import numpy as np

from easydict import EasyDict as ed


def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)

def debug_tile(out, size=(100, 100)):
    debugs = []
    for debs in out['debug']:
        debug = []
        for deb in debs:
            log = torch.sigmoid(deb).cpu().detach().numpy().squeeze()
            log = (log - log.min()) / (log.max() - log.min())
            log *= 255
            log = log.astype(np.uint8)
            log = cv2.cvtColor(log, cv2.COLOR_GRAY2RGB)
            log = cv2.resize(log, size)
            debug.append(log)
        debugs.append(np.vstack(debug))
    return np.hstack(debugs)



def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    decay = decay_rate ** (epoch // decay_epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] *= decay

def print_trainable_parameters(model, verbose=True):
    total_params = 0
    trainable_params = 0
    frozen_params = 0
    
    # 收集参数信息
    param_info = []
    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        
        # 换算为 M 为单位 (百万)
        num_params_m = num_params / 1_000_000.0
        
        if param.requires_grad:
            trainable_params += num_params
            status_flag = "Trainable"
        else:
            frozen_params += num_params
            status_flag = "Frozen   "
            
        param_info.append((status_flag, name, num_params_m))
    
    if verbose:
        # 打印分隔线和新表头
        print("\n" + "=" * 100)
        print(f"{'【Frozen or Trainable】':<25} {'[name]':<55} {'[Parameters (M)]':<15}")
        print("-" * 100)
        
        for status, name, params_m in param_info:
            # 如果名字太长进行截断，腾出空间对齐 (保留后半段往往更能看出是哪一层，或者你可以自己选择保留前半段)
            if len(name) > 52:
                name_display = "..." + name[-49:]
            else:
                name_display = name
                
            # 打印详情，params_m 保留 3 位小数
            print(f"{status:<25} {name_display:<55} {params_m:<15.3f}M")
        print("=" * 100)
    
    # 汇总输出
    trainable_ratio = 100.0 * trainable_params / total_params if total_params > 0 else 0.0
    
    # 汇总也同步提供了 M 单位和绝对数量的双重对照
    print(f"Total parameters:     {total_params / 1_000_000.0:.3f} M  ({total_params:,})")
    print(f"Trainable parameters: {trainable_params / 1_000_000.0:.3f} M  ({trainable_params:,}) -> {trainable_ratio:.2f}%")
    print(f"Frozen parameters:    {frozen_params / 1_000_000.0:.3f} M  ({frozen_params:,}) -> {100.0 - trainable_ratio:.2f}%")
    print("=" * 100 + "\n")
class AvgMeter(object):
    def __init__(self, num=40):
        self.num = num
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.losses = []

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.losses.append(val)

    def show(self):
        return torch.mean(torch.stack(self.losses[np.maximum(len(self.losses)-self.num, 0):]))


