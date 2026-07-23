import torch
import torch.nn.functional as F
import numpy as np
import os
import argparse

from build_sam import sam_model_registry
from dataloader import get_loader,test_dataset

import scipy.io as scio 
import cv2

parser = argparse.ArgumentParser()
parser.add_argument('--pth_path', type=str, default='./models/MDSAM/MDSAM-best.pth')
parser.add_argument('--trainsize', type=int,default=384, help='training dataset size')
parser.add_argument('--patch_size', type=int,default=16, help='training dataset patch size')
parser.add_argument('--model_type', type=str, default='vit_b')
for _data_name in ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']:
    
    print('-----------strating -------------')
    
    data_path = './data/PraNet/TestDataset/{}/'.format(_data_name)
    save_path = './result/MDSAM/{}/'.format(_data_name)
    
    
    opt   = parser.parse_args()
    model = sam_model_registry[opt.model_type](opt)
    
    model.load_state_dict(torch.load(opt.pth_path))
    model.cuda()
    model.eval()

    os.makedirs(save_path, exist_ok=True)
    
    image_root = '{}/images/'.format(data_path)
    gt_root    = '{}/masks/'.format(data_path)
    

    test_loader = test_dataset(image_root, gt_root, opt.trainsize)

    for i in range(test_loader.size):
        
        print(['--------------processing-------------', i])
        
        image, gt, name = test_loader.load_data()
        
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        res = model(image)

        res = F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        res=res>0.5
        cv2.imwrite(save_path+name, res*255)