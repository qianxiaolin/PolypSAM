
from torch.optim.lr_scheduler import CosineAnnealingLR
import pandas as pd
import torch
from torch.autograd import Variable
import os
import argparse
from datetime import datetime

from dataloader import get_loader, test_dataset

import torch.nn.functional as F
import numpy as np
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
from build_sam import sam_model_registry
from utils.utils import print_trainable_parameters,clip_gradient,adjust_lr
def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def test(model, path, dataset):

    data_path = os.path.join(path, dataset)
    image_root = '{}/images/'.format(data_path)
    gt_root = '{}/masks/'.format(data_path)
    model.eval()
    num1 = len(os.listdir(gt_root))
    test_loader = test_dataset(image_root, gt_root, model.image_encoder.img_size)
    DSC = 0.0
    for _ in tqdm(range(num1), desc=f"Epoch [{epoch}] Testing {dataset}", unit="batch"):
        image, gt ,_= test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.cuda()

        with torch.no_grad():
         
            res = model(image)
          
        # eval Dice
        res = F.interpolate(res , size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        input = res
        target = np.array(gt)
        N = gt.shape
        smooth = 1
        input_flat = np.reshape(input, (-1))
        target_flat = np.reshape(target, (-1))
        intersection = (input_flat * target_flat)
        dice = (2 * intersection.sum() + smooth) / (input.sum() + target.sum() + smooth)
        dice = '{:.4f}'.format(dice)
        dice = float(dice)
        DSC = DSC + dice

    return DSC / num1


def train(train_loader, model, optimizer, epoch, test_path,scaler=None):
    model.train()
    global best

    for i,pack in enumerate(tqdm(train_loader, desc=f"Epoch [{epoch}] Training", unit="batch"), start=1):
    # for i, pack in enumerate(train_loader, start=1):
        
        optimizer.zero_grad()
            # ---- data prepare ----
        images, gts = pack
        images = Variable(images).cuda()
        gts = Variable(gts).cuda()
    
        if opt.amp:
            with autocast():
                pred = model(images)
                if pred.shape[2:] != gts.shape[2:]:
                    pred = F.interpolate(pred,size=gts.shape[2:],mode='bilinear',align_corners=False)
                loss = structure_loss(pred, gts)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_gradient(optimizer, opt.clip)
            scaler.step(optimizer)
            scaler.update()

        else:
            pred = model(images, return_aux=True)

            if pred.shape[2:] != gts.shape[2:]:
                pred = F.interpolate(pred,size=gts.shape[2:],mode='bilinear',align_corners=False)

            loss = structure_loss(pred, gts)
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()


    save_path = (opt.train_save)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
   
    if (epoch + 1) % 10 == 0:
        torch.save(model.state_dict(), save_path +str(epoch)+ 'MDSAM.pth')
     

    epoch_results = {'Epoch': epoch}
    
    # 每轮的数据集测试结果写入excel： epoch，CVC-300，CVC-ClinicDB....
    all_dice=0
    for dataset in ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']:
        dice = test(model, test_path, dataset)
        logging.info('epoch: {}, dataset: {}, dice: {}'.format(epoch, dataset, dice))
        epoch_results[dataset] = dice
        all_dice += dice
    meandice = all_dice / 5
    res_str = f"Epoch [{epoch}] " + " | ".join([f"{ds}: {score:.4f}" for ds, score in epoch_results.items()])
    print(res_str)
   
    excel_file = os.path.join(save_path, 'test_results.xlsx')
    df_epoch = pd.DataFrame([epoch_results])
    if os.path.exists(excel_file):
        df_existing = pd.read_excel(excel_file)
        df_updated = pd.concat([df_existing, df_epoch], ignore_index=True)
        df_updated.to_excel(excel_file, index=False)
    else:
        df_epoch.to_excel(excel_file, index=False)

        
    if meandice > best:
        best = meandice
        torch.save(model.state_dict(), save_path + f'MDSAM-best.pth')
        print('##############################################################################best dice:', best)
        logging.info('##############################################################################best:{}'.format(best))


if __name__ == '__main__':
    model_name = 'MDSAM'
    ###############################################
    parser = argparse.ArgumentParser()

    parser.add_argument('--epoch', type=int,default=100, help='epoch number')
    parser.add_argument('--lr', type=float,default=2e-4, help='learning rate')
    parser.add_argument('--eta_min', type=float, default=1e-6, help='minimum lr for cosine annealing')
    parser.add_argument('--optimizer', type=str,default='AdamW', help='choosing optimizer AdamW or SGD')
    parser.add_argument('--augmentation',default=True, help='choose to do random flip rotation')
    parser.add_argument('--batchsize', type=int,default=4, help='training batch size')
    parser.add_argument('--trainsize', type=int,default=384, help='training dataset size')
    parser.add_argument('--patch_size', type=int,default=16, help='training dataset patch size')

    parser.add_argument('--clip', type=float,default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float,default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int,default=30, help='every n epochs decay learning rate')
    parser.add_argument('--train_path', type=str,default='/root/autodl-fs/PraNet/TrainDataset/',help='path to train dataset')
    parser.add_argument('--test_path', type=str,default='/root/autodl-fs/PraNet/TestDataset/',help='path to testing Kvasir dataset')

    parser.add_argument('--model_type', type=str, default='vit_b')
    parser.add_argument('--sam_ckpt', type=str, default=r'./sam_vit_b_01ec64.pth')
    parser.add_argument('--train_save', type=str,default='./models/'+model_name+'/')
    parser.add_argument('--amp', action='store_true',default=True,help='use automatic mixed precision training')
 

    opt = parser.parse_args()
   
    model =sam_model_registry[opt.model_type](opt=opt,checkpoint=opt.sam_ckpt).cuda()

    best = 0

    params=[]

    for k,v in model.named_parameters():
        if "image_encoder" in k:
            if "adapter" in k:
                params.append(v)
            elif "neck" in k:
                params.append(v)
            else:
                v.requires_grad = False
        elif "prompt_encoder" in k:
            params.append(v)
        elif "mask_decoder" in k:
            params.append(v)
    
    print_trainable_parameters(model)
    
    if opt.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(params, opt.lr, weight_decay=1e-2)
    else:
        optimizer = torch.optim.SGD(params, opt.lr, weight_decay=1e-2, momentum=0.9)

    image_root = '{}/images/'.format(opt.train_path)
    gt_root = '{}/masks/'.format(opt.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=opt.batchsize, trainsize=opt.trainsize,
                              augmentation=opt.augmentation)
    total_step = len(train_loader)

    if opt.amp:
        scaler = GradScaler()
    else:
        scaler = None
    print("#" * 20, "Start Training", "#" * 20)
    scheduler = CosineAnnealingLR(optimizer, T_max=opt.epoch, eta_min=opt.eta_min)

    for epoch in range(1, opt.epoch):
        # adjust_lr(optimizer, opt.lr, epoch, 0.1, 50)
        train(train_loader, model, optimizer, epoch, opt.test_path,scaler)
        scheduler.step()
    
