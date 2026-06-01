import os
import gc
import numpy as np
import torch
from torchvision import transforms
import argparse 
import sys
sys.path.append('../')

from alalib.backdoor_attack.utils_svhn.backdoor_generate_poison_index import generate_poison_index_from_label_transform
from alalib.backdoor_attack.utils_svhn.aggregate_block.bd_attack_generate import bd_attack_img_trans_generate, bd_attack_label_trans_generate, bd_attack_img_trans_generate_only_trigger, bd_attack_img_trans_generate_only_replace

sig_f = 6
sig_delta = 50


def get_preprocess_function(dataset, device):

    if dataset.lower() == "mnist" or dataset.lower() == 'fashionmnist':
        def preprocess(trigger):
            trigger = torch.from_numpy(trigger).to(device)
            return trigger / 255.0, None
    elif dataset.lower() == "cifar10":
        def preprocess(trigger):
            trigger = torch.from_numpy(trigger).to(device)
            trigger = trigger / 255.0  # 归一化到 [0,1]
            normalizer = transforms.Compose([transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
            trigger = normalizer(trigger)
            return trigger, normalizer  # 进行标准化\
    elif dataset.lower() == "svhn":
        def preprocess(trigger):
            trigger = torch.from_numpy(trigger).to(device)
            trigger = trigger / 255.0  # 归一化到 [0,1]
            normalizer = transforms.Compose([transforms.Normalize((0.4377, 0.4438, 0.4728), (0.198, 0.201, 0.197))])
            trigger = normalizer(trigger)
            return trigger, normalizer  # 进行标准化
    else:
        raise ValueError("Unsupported dataset. Choose either 'mnist' or 'cifar10'.")
    
    return preprocess

def get_normalizer(dataset):

    if dataset.lower() == "mnist":
        return None
    elif dataset.lower() == "cifar10":
        normalizer = transforms.Compose( [transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))] )
        return normalizer  # 进行标准化
    elif dataset.lower() == "svhn":
        normalizer = transforms.Compose( [transforms.Normalize((0.4377, 0.4438, 0.4728), (0.198, 0.201, 0.197))] )
        return normalizer  # 进行标准化
    
    return preprocess

def one_hot_to_tensor(index, num_classes, device='cuda:0'):
    one_hot = torch.zeros(num_classes, device=device)  # 创建全零张量
    one_hot[index] = 1.0  # 设置对应索引位置为 1
    # print(one_hot.dtype)
    return one_hot


def generate_poisoned_samples(attack, input_x, input_y, patch_mask_path=None, attack_label_trans='all2one', attack_target=0, attack_label_shift_amount=1,num_classes=10, preprocess=None, device='cpu', attack_train_blended_alpha=0.2, ds=None):
    numpy_x = input_x.detach().cpu().numpy()
    numpy_x = numpy_x.transpose(0, 2, 3, 1)
    img_size = numpy_x.shape[1:]
    backdoor_trans_args = argparse.Namespace()
    backdoor_trans_args.attack = attack
    backdoor_trans_args.img_size = img_size
    backdoor_trans_args.patch_mask_path = patch_mask_path
    backdoor_trans_args.preprocess = preprocess
    backdoor_trans_args.device = device
    backdoor_trans_args.attack_train_blended_alpha = attack_train_blended_alpha
    backdoor_trans_args.reduced_amplitude = 1.0
    backdoor_trans_args.attack_train_replace_imgs_path = patch_mask_path
    backdoor_trans_args.sig_f = sig_f
    backdoor_trans_args.sig_delta = sig_delta
    backdoor_trans_args.channel_list= [1,2]
    backdoor_trans_args.magnitude= 30
    backdoor_trans_args.YUV= True
    backdoor_trans_args.window_size= 32
    backdoor_trans_args.pos_list= [[15,15],[31,31]]

    # print('bd begin')
    backdoor_trans_args.normalizer = get_normalizer(ds)
    train_bd_transform, test_bd_transform = bd_attack_img_trans_generate(backdoor_trans_args)
    # print('bd finished')
    backdoor_label_trans_args = argparse.Namespace()
    backdoor_label_trans_args.attack_label_trans = attack_label_trans
    backdoor_label_trans_args.attack_target = attack_target
    backdoor_label_trans_args.attack_label_shift_amount = attack_label_shift_amount
    backdoor_label_trans_args.num_classes = num_classes
    bd_label_transform = bd_attack_label_trans_generate(backdoor_label_trans_args)
    
    #todo: 改成ratio
    if attack in ['label_consistent', 'sig', 'ftrojann']:
        tmp_labels = torch.argmax(input_y, dim=1)
        train_poison_index = (tmp_labels == attack_target)
        train_poison_index = np.array([int(x) for x in train_poison_index], dtype=np.float64)
    else:
        train_poison_index = np.ones(len(input_x), dtype=np.float64)
    print('testtest', len(tmp_labels), len(train_poison_index))
    train_poison_index = torch.tensor(train_poison_index)
    # bd_img_list = []
    # bd_label_list = []
    # for idx, select_index in enumerate(train_poison_index):
    #     if select_index == 1:
    #         img = input_x[idx]
    #         label = input_y[idx]
    #         # print('test')
    #         # print(img.shape)
    #         img = train_bd_transform(img)
    #         # print(img.shape)
    #         label = np.where(label.detach().cpu().numpy()==1)
    #         bd_label = bd_label_transform(label)
    #         bd_label = one_hot_to_tensor(bd_label, num_classes, device)
    #         bd_img_list.append(img)
    #         bd_label_list.append(bd_label)
    #     else:
    #         img = input_x[idx]
    #         label = input_y[idx]
    #         bd_img_list.append(img)
    #         bd_label_list.append(bd_label)
            
    batch_size =  5000 # 设定 batch_size
    bd_img_list = []
    bd_label_list = []

    num_samples = len(input_x)
    num_batches = (num_samples + batch_size - 1) // batch_size  # 计算总批次数
    
    for i in range(num_batches):
        # print('batch%s/%s'%(i, num_batches))
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, num_samples)

        batch_x = input_x[start_idx:end_idx].to(device)
        batch_y = input_y[start_idx:end_idx].to(device)
        batch_poison_index = train_poison_index[start_idx:end_idx].to(device)
        # print(type(batch_poison_index))
        # 找到需要变换的索引
        # print(batch_x.shape)
        print(batch_y.dtype)
        selected_indices = batch_poison_index.nonzero().squeeze()
        # print(batch_x[selected_indices].shape)
        if selected_indices.numel() > 0:  # 确保有需要转换的样本
            batch_x[selected_indices] = train_bd_transform(batch_x[selected_indices], target=batch_y[selected_indices], image_serial_id=selected_indices)
            transformed_labels = bd_label_transform(batch_y[selected_indices].detach().cpu().numpy())
            batch_y[selected_indices] = one_hot_to_tensor(transformed_labels, num_classes, device)
        # print('patch finished')
        bd_img_list.append(batch_x.cpu())
        bd_label_list.append(batch_y.cpu())
        # print('appebd finished')
        del batch_x, batch_y, batch_poison_index
        gc.collect()
        torch.cuda.empty_cache()
    
    # 拼接回完整数据集
    # print('stamp start')
    bd_img_list = torch.cat(bd_img_list, dim=0)
    bd_label_list = torch.cat(bd_label_list, dim=0)
    # print('stawp finished')
    # batch_size = 64  # 设定 batch_size
    # bd_img_list = []
    # bd_label_list = []

    # num_samples = len(input_x)
    # num_batches = (num_samples + batch_size - 1) // batch_size  # 计算总批次数

    # for i in range(num_batches):
    #     start_idx = i * batch_size
    #     end_idx = min((i + 1) * batch_size, num_samples)

    #     batch_x = input_x[start_idx:end_idx]
    #     batch_y = input_y[start_idx:end_idx]
    #     batch_poison_index = train_poison_index[start_idx:end_idx]

    #     # 找到需要变换的索引
    #     selected_indices = batch_poison_index.nonzero().squeeze()

    #     if selected_indices.numel() > 0:  # 确保有需要转换的样本
    #         with torch.no_grad():
    #             # 对选中的样本应用变换
    #             batch_x[selected_indices] = train_bd_transform(batch_x[selected_indices])

    #             # 转换标签
    #             transformed_labels = bd_label_transform(batch_y[selected_indices].detach().cpu().numpy())
    #             batch_y[selected_indices] = one_hot_to_tensor(transformed_labels, num_classes, 'cpu')

    #     # 如果这是第一个批次，则初始化
    #     if len(bd_img_list) == 0:
    #         bd_img_list = batch_x
    #         bd_label_list = batch_y
    #     else:
    #         # 拼接当前批次
    #         bd_img_list = torch.cat([bd_img_list, batch_x], dim=0)
    #         bd_label_list = torch.cat([bd_label_list, batch_y], dim=0)

    #     # 清理当前批次数据（减少内存使用）
    #     del batch_x, batch_y, batch_poison_index
    #     gc.collect()
    #     torch.cuda.empty_cache()

        
    # bd_img_list = torch.stack(bd_img_list)
    # bd_label_list = torch.stack(bd_label_list)
    return bd_img_list, bd_label_list
            
    
def generate_poisoned_samples_test(attack, input_x, input_y, patch_mask_path=None, attack_label_trans='all2one', attack_target=0, attack_label_shift_amount=1,num_classes=10, preprocess=None, device='cpu', attack_train_blended_alpha=0.2, ds=None):
    numpy_x = input_x.detach().cpu().numpy()
    numpy_x = numpy_x.transpose(0, 2, 3, 1)
    img_size = numpy_x.shape[1:]
    backdoor_trans_args = argparse.Namespace()
    backdoor_trans_args.attack = attack
    backdoor_trans_args.img_size = img_size
    backdoor_trans_args.patch_mask_path = patch_mask_path
    backdoor_trans_args.preprocess = preprocess
    backdoor_trans_args.device = device
    backdoor_trans_args.attack_train_blended_alpha = attack_train_blended_alpha
    backdoor_trans_args.reduced_amplitude = 1.0
    backdoor_trans_args.attack_train_replace_imgs_path = patch_mask_path
    # print('bd begin')
    backdoor_trans_args.normalizer = get_normalizer(ds)
    backdoor_trans_args.sig_f = sig_f
    backdoor_trans_args.sig_delta = sig_delta
    backdoor_trans_args.channel_list= [1,2]
    backdoor_trans_args.magnitude= 30
    backdoor_trans_args.YUV= True
    backdoor_trans_args.window_size= 32
    backdoor_trans_args.pos_list= [[15,15],[31,31]]
    train_bd_transform, test_bd_transform = bd_attack_img_trans_generate(backdoor_trans_args)
    # print('bd finished')
    if attack == 'label_consistent':
        train_bd_transform = test_bd_transform
    backdoor_label_trans_args = argparse.Namespace()
    backdoor_label_trans_args.attack_label_trans = attack_label_trans
    backdoor_label_trans_args.attack_target = attack_target
    backdoor_label_trans_args.attack_label_shift_amount = attack_label_shift_amount
    backdoor_label_trans_args.num_classes = num_classes
    bd_label_transform = bd_attack_label_trans_generate(backdoor_label_trans_args)
    
    #todo: 改成ratio
    # if attack == 'label_consistent':
    #     tmp_labels = torch.argmax(input_y, dim=1)
    #     train_poison_index = (tmp_labels == attack_target)
    #     train_poison_index = np.array([int(x) for x in train_poison_index], dtype=np.float64)
    # else:
    train_poison_index = np.ones(len(input_x), dtype=np.float64)
    train_poison_index = torch.tensor(train_poison_index)
    # bd_img_list = []
    # bd_label_list = []
    # for idx, select_index in enumerate(train_poison_index):
    #     if select_index == 1:
    #         img = input_x[idx]
    #         label = input_y[idx]
    #         # print('test')
    #         # print(img.shape)
    #         img = train_bd_transform(img)
    #         # print(img.shape)
    #         label = np.where(label.detach().cpu().numpy()==1)
    #         bd_label = bd_label_transform(label)
    #         bd_label = one_hot_to_tensor(bd_label, num_classes, device)
    #         bd_img_list.append(img)
    #         bd_label_list.append(bd_label)
    #     else:
    #         img = input_x[idx]
    #         label = input_y[idx]
    #         bd_img_list.append(img)
    #         bd_label_list.append(bd_label)
            
    batch_size =  5000 # 设定 batch_size
    bd_img_list = []
    bd_label_list = []

    num_samples = len(input_x)
    num_batches = (num_samples + batch_size - 1) // batch_size  # 计算总批次数
    
    for i in range(num_batches):
        # print('batch%s/%s'%(i, num_batches))
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, num_samples)

        batch_x = input_x[start_idx:end_idx].to(device)
        batch_y = input_y[start_idx:end_idx].to(device)
        batch_poison_index = train_poison_index[start_idx:end_idx].to(device)
        # print(type(batch_poison_index))
        # 找到需要变换的索引
        # print(batch_x.shape)
        selected_indices = batch_poison_index.nonzero().squeeze()
        # print(batch_x[selected_indices].shape)
        if selected_indices.numel() > 0:  # 确保有需要转换的样本
            batch_x[selected_indices] = train_bd_transform(batch_x[selected_indices], target=batch_y[selected_indices], image_serial_id=selected_indices)
            transformed_labels = bd_label_transform(batch_y[selected_indices].detach().cpu().numpy())
            batch_y[selected_indices] = one_hot_to_tensor(transformed_labels, num_classes, device)
        # print('patch finished')
        bd_img_list.append(batch_x.cpu())
        bd_label_list.append(batch_y.cpu())
        # print('appebd finished')
        del batch_x, batch_y, batch_poison_index
        gc.collect()
        torch.cuda.empty_cache()
    
    # 拼接回完整数据集
    # print('stamp start')
    bd_img_list = torch.cat(bd_img_list, dim=0)
    bd_label_list = torch.cat(bd_label_list, dim=0)
    # print('stawp finished')
    # batch_size = 64  # 设定 batch_size
    # bd_img_list = []
    # bd_label_list = []

    # num_samples = len(input_x)
    # num_batches = (num_samples + batch_size - 1) // batch_size  # 计算总批次数

    # for i in range(num_batches):
    #     start_idx = i * batch_size
    #     end_idx = min((i + 1) * batch_size, num_samples)

    #     batch_x = input_x[start_idx:end_idx]
    #     batch_y = input_y[start_idx:end_idx]
    #     batch_poison_index = train_poison_index[start_idx:end_idx]

    #     # 找到需要变换的索引
    #     selected_indices = batch_poison_index.nonzero().squeeze()

    #     if selected_indices.numel() > 0:  # 确保有需要转换的样本
    #         with torch.no_grad():
    #             # 对选中的样本应用变换
    #             batch_x[selected_indices] = train_bd_transform(batch_x[selected_indices])

    #             # 转换标签
    #             transformed_labels = bd_label_transform(batch_y[selected_indices].detach().cpu().numpy())
    #             batch_y[selected_indices] = one_hot_to_tensor(transformed_labels, num_classes, 'cpu')

    #     # 如果这是第一个批次，则初始化
    #     if len(bd_img_list) == 0:
    #         bd_img_list = batch_x
    #         bd_label_list = batch_y
    #     else:
    #         # 拼接当前批次
    #         bd_img_list = torch.cat([bd_img_list, batch_x], dim=0)
    #         bd_label_list = torch.cat([bd_label_list, batch_y], dim=0)

    #     # 清理当前批次数据（减少内存使用）
    #     del batch_x, batch_y, batch_poison_index
    #     gc.collect()
    #     torch.cuda.empty_cache()

        
    # bd_img_list = torch.stack(bd_img_list)
    # bd_label_list = torch.stack(bd_label_list)
    return bd_img_list, bd_label_list   
    

def generate_poisoned_samples_only_trigger(attack, input_x, input_y, patch_mask_path=None, attack_label_trans='all2one', attack_target=0, attack_label_shift_amount=1,num_classes=10, preprocess=None, device='cpu', attack_train_blended_alpha=0.2, ds=None):
    numpy_x = input_x.detach().cpu().numpy()
    numpy_x = numpy_x.transpose(0, 2, 3, 1)
    img_size = numpy_x.shape[1:]
    backdoor_trans_args = argparse.Namespace()
    backdoor_trans_args.attack = attack
    backdoor_trans_args.img_size = img_size
    backdoor_trans_args.patch_mask_path = patch_mask_path
    backdoor_trans_args.preprocess = preprocess
    backdoor_trans_args.device = device
    backdoor_trans_args.attack_train_blended_alpha = attack_train_blended_alpha
    backdoor_trans_args.reduced_amplitude = 1.0
    backdoor_trans_args.attack_train_replace_imgs_path = patch_mask_path
    backdoor_trans_args.sig_f = sig_f
    backdoor_trans_args.sig_delta = sig_delta
    # print('bd begin')
    backdoor_trans_args.channel_list= [1,2]
    backdoor_trans_args.magnitude= 30
    backdoor_trans_args.YUV= True
    backdoor_trans_args.window_size= 32
    backdoor_trans_args.pos_list= [[15,15],[31,31]]
    backdoor_trans_args.normalizer = get_normalizer(ds)
    train_bd_transform, test_bd_transform = bd_attack_img_trans_generate_only_trigger(backdoor_trans_args)
    # print('bd finished')
    backdoor_label_trans_args = argparse.Namespace()
    backdoor_label_trans_args.attack_label_trans = attack_label_trans
    backdoor_label_trans_args.attack_target = attack_target
    backdoor_label_trans_args.attack_label_shift_amount = attack_label_shift_amount
    backdoor_label_trans_args.num_classes = num_classes
    bd_label_transform = bd_attack_label_trans_generate(backdoor_label_trans_args)
    
    #todo: 改成ratio
    if attack == 'label_consistent':
        tmp_labels = torch.argmax(input_y, dim=1)
        train_poison_index = (tmp_labels == attack_target)
        train_poison_index = np.array([int(x) for x in train_poison_index], dtype=np.float64)
    else:
        train_poison_index = np.ones(len(input_x), dtype=np.float64)
    # print('testtest', len(tmp_labels), len(train_poison_index))
    train_poison_index = torch.tensor(train_poison_index)
    # bd_img_list = []
    # bd_label_list = []
    # for idx, select_index in enumerate(train_poison_index):
    #     if select_index == 1:
    #         img = input_x[idx]
    #         label = input_y[idx]
    #         # print('test')
    #         # print(img.shape)
    #         img = train_bd_transform(img)
    #         # print(img.shape)
    #         label = np.where(label.detach().cpu().numpy()==1)
    #         bd_label = bd_label_transform(label)
    #         bd_label = one_hot_to_tensor(bd_label, num_classes, device)
    #         bd_img_list.append(img)
    #         bd_label_list.append(bd_label)
    #     else:
    #         img = input_x[idx]
    #         label = input_y[idx]
    #         bd_img_list.append(img)
    #         bd_label_list.append(bd_label)
            
    batch_size =  5000 # 设定 batch_size
    bd_img_list = []
    bd_label_list = []

    num_samples = len(input_x)
    num_batches = (num_samples + batch_size - 1) // batch_size  # 计算总批次数
    
    for i in range(num_batches):
        # print('batch%s/%s'%(i, num_batches))
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, num_samples)

        batch_x = input_x[start_idx:end_idx].to(device)
        batch_y = input_y[start_idx:end_idx].to(device)
        batch_poison_index = train_poison_index[start_idx:end_idx].to(device)
        # print(type(batch_poison_index))
        # 找到需要变换的索引
        # print(input_x.dtype)
        # print('test',batch_x.dtype)
        selected_indices = batch_poison_index.nonzero().squeeze()
        # print(batch_x[selected_indices].shape)
        if selected_indices.numel() > 0:  # 确保有需要转换的样本
            batch_x[selected_indices] = train_bd_transform(batch_x[selected_indices], target=batch_y[selected_indices], image_serial_id=selected_indices)
            transformed_labels = bd_label_transform(batch_y[selected_indices].detach().cpu().numpy())
            batch_y[selected_indices] = one_hot_to_tensor(transformed_labels, num_classes, device)
        # print('patch finished')
        bd_img_list.append(batch_x.cpu())
        bd_label_list.append(batch_y.cpu())
        # print('appebd finished')
        del batch_x, batch_y, batch_poison_index
        gc.collect()
        torch.cuda.empty_cache()
    
    # 拼接回完整数据集
    # print('stamp start')
    bd_img_list = torch.cat(bd_img_list, dim=0)
    bd_label_list = torch.cat(bd_label_list, dim=0)
    # print('stawp finished')
    # batch_size = 64  # 设定 batch_size
    # bd_img_list = []
    # bd_label_list = []

    # num_samples = len(input_x)
    # num_batches = (num_samples + batch_size - 1) // batch_size  # 计算总批次数

    # for i in range(num_batches):
    #     start_idx = i * batch_size
    #     end_idx = min((i + 1) * batch_size, num_samples)

    #     batch_x = input_x[start_idx:end_idx]
    #     batch_y = input_y[start_idx:end_idx]
    #     batch_poison_index = train_poison_index[start_idx:end_idx]

    #     # 找到需要变换的索引
    #     selected_indices = batch_poison_index.nonzero().squeeze()

    #     if selected_indices.numel() > 0:  # 确保有需要转换的样本
    #         with torch.no_grad():
    #             # 对选中的样本应用变换
    #             batch_x[selected_indices] = train_bd_transform(batch_x[selected_indices])

    #             # 转换标签
    #             transformed_labels = bd_label_transform(batch_y[selected_indices].detach().cpu().numpy())
    #             batch_y[selected_indices] = one_hot_to_tensor(transformed_labels, num_classes, 'cpu')

    #     # 如果这是第一个批次，则初始化
    #     if len(bd_img_list) == 0:
    #         bd_img_list = batch_x
    #         bd_label_list = batch_y
    #     else:
    #         # 拼接当前批次
    #         bd_img_list = torch.cat([bd_img_list, batch_x], dim=0)
    #         bd_label_list = torch.cat([bd_label_list, batch_y], dim=0)

    #     # 清理当前批次数据（减少内存使用）
    #     del batch_x, batch_y, batch_poison_index
    #     gc.collect()
    #     torch.cuda.empty_cache()

        
    # bd_img_list = torch.stack(bd_img_list)
    # bd_label_list = torch.stack(bd_label_list)
    return bd_img_list, bd_label_list


def generate_poisoned_samples_only_replace(attack, input_x, input_y, patch_mask_path=None, attack_label_trans='all2one', attack_target=0, attack_label_shift_amount=1,num_classes=10, preprocess=None, device='cpu', attack_train_blended_alpha=0.2, ds=None):
    numpy_x = input_x.detach().cpu().numpy()
    numpy_x = numpy_x.transpose(0, 2, 3, 1)
    img_size = numpy_x.shape[1:]
    backdoor_trans_args = argparse.Namespace()
    backdoor_trans_args.attack = attack
    backdoor_trans_args.img_size = img_size
    backdoor_trans_args.patch_mask_path = patch_mask_path
    backdoor_trans_args.preprocess = preprocess
    backdoor_trans_args.device = device
    backdoor_trans_args.attack_train_blended_alpha = attack_train_blended_alpha
    backdoor_trans_args.reduced_amplitude = 1.0
    backdoor_trans_args.attack_train_replace_imgs_path = patch_mask_path
    backdoor_trans_args.sig_f = sig_f
    backdoor_trans_args.sig_delta = sig_delta
    # print('bd begin')
    backdoor_trans_args.channel_list= [1,2]
    backdoor_trans_args.magnitude= 30
    backdoor_trans_args.YUV= True
    backdoor_trans_args.window_size= 32
    backdoor_trans_args.pos_list= [[15,15],[31,31]]
    backdoor_trans_args.normalizer = get_normalizer(ds)
    train_bd_transform, test_bd_transform = bd_attack_img_trans_generate_only_replace(backdoor_trans_args)
    # print('bd finished')
    backdoor_label_trans_args = argparse.Namespace()
    backdoor_label_trans_args.attack_label_trans = attack_label_trans
    backdoor_label_trans_args.attack_target = attack_target
    backdoor_label_trans_args.attack_label_shift_amount = attack_label_shift_amount
    backdoor_label_trans_args.num_classes = num_classes
    bd_label_transform = bd_attack_label_trans_generate(backdoor_label_trans_args)
    
    #todo: 改成ratio
    if attack == 'label_consistent':
        tmp_labels = torch.argmax(input_y, dim=1)
        train_poison_index = (tmp_labels == attack_target)
        train_poison_index = np.array([int(x) for x in train_poison_index], dtype=np.float64)
    else:
        train_poison_index = np.ones(len(input_x), dtype=np.float64)
    print('testtest', len(tmp_labels), len(train_poison_index))
    train_poison_index = torch.tensor(train_poison_index)
    # bd_img_list = []
    # bd_label_list = []
    # for idx, select_index in enumerate(train_poison_index):
    #     if select_index == 1:
    #         img = input_x[idx]
    #         label = input_y[idx]
    #         # print('test')
    #         # print(img.shape)
    #         img = train_bd_transform(img)
    #         # print(img.shape)
    #         label = np.where(label.detach().cpu().numpy()==1)
    #         bd_label = bd_label_transform(label)
    #         bd_label = one_hot_to_tensor(bd_label, num_classes, device)
    #         bd_img_list.append(img)
    #         bd_label_list.append(bd_label)
    #     else:
    #         img = input_x[idx]
    #         label = input_y[idx]
    #         bd_img_list.append(img)
    #         bd_label_list.append(bd_label)
            
    batch_size =  5000 # 设定 batch_size
    bd_img_list = []
    bd_label_list = []

    num_samples = len(input_x)
    num_batches = (num_samples + batch_size - 1) // batch_size  # 计算总批次数
    
    for i in range(num_batches):
        # print('batch%s/%s'%(i, num_batches))
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, num_samples)

        batch_x = input_x[start_idx:end_idx].to(device)
        batch_y = input_y[start_idx:end_idx].to(device)
        batch_poison_index = train_poison_index[start_idx:end_idx].to(device)
        # print(type(batch_poison_index))
        # 找到需要变换的索引
        # print(batch_x.shape)
        print(batch_y.dtype)
        selected_indices = batch_poison_index.nonzero().squeeze()
        # print(batch_x[selected_indices].shape)
        if selected_indices.numel() > 0:  # 确保有需要转换的样本
            batch_x[selected_indices] = train_bd_transform(batch_x[selected_indices], target=batch_y[selected_indices], image_serial_id=selected_indices)
            transformed_labels = bd_label_transform(batch_y[selected_indices].detach().cpu().numpy())
            batch_y[selected_indices] = one_hot_to_tensor(transformed_labels, num_classes, device)
        # print('patch finished')
        bd_img_list.append(batch_x.cpu())
        bd_label_list.append(batch_y.cpu())
        # print('appebd finished')
        del batch_x, batch_y, batch_poison_index
        gc.collect()
        torch.cuda.empty_cache()
    
    # 拼接回完整数据集
    # print('stamp start')
    bd_img_list = torch.cat(bd_img_list, dim=0)
    bd_label_list = torch.cat(bd_label_list, dim=0)
    # print('stawp finished')
    # batch_size = 64  # 设定 batch_size
    # bd_img_list = []
    # bd_label_list = []

    # num_samples = len(input_x)
    # num_batches = (num_samples + batch_size - 1) // batch_size  # 计算总批次数

    # for i in range(num_batches):
    #     start_idx = i * batch_size
    #     end_idx = min((i + 1) * batch_size, num_samples)

    #     batch_x = input_x[start_idx:end_idx]
    #     batch_y = input_y[start_idx:end_idx]
    #     batch_poison_index = train_poison_index[start_idx:end_idx]

    #     # 找到需要变换的索引
    #     selected_indices = batch_poison_index.nonzero().squeeze()

    #     if selected_indices.numel() > 0:  # 确保有需要转换的样本
    #         with torch.no_grad():
    #             # 对选中的样本应用变换
    #             batch_x[selected_indices] = train_bd_transform(batch_x[selected_indices])

    #             # 转换标签
    #             transformed_labels = bd_label_transform(batch_y[selected_indices].detach().cpu().numpy())
    #             batch_y[selected_indices] = one_hot_to_tensor(transformed_labels, num_classes, 'cpu')

    #     # 如果这是第一个批次，则初始化
    #     if len(bd_img_list) == 0:
    #         bd_img_list = batch_x
    #         bd_label_list = batch_y
    #     else:
    #         # 拼接当前批次
    #         bd_img_list = torch.cat([bd_img_list, batch_x], dim=0)
    #         bd_label_list = torch.cat([bd_label_list, batch_y], dim=0)

    #     # 清理当前批次数据（减少内存使用）
    #     del batch_x, batch_y, batch_poison_index
    #     gc.collect()
    #     torch.cuda.empty_cache()

        
    # bd_img_list = torch.stack(bd_img_list)
    # bd_label_list = torch.stack(bd_label_list)
    return bd_img_list, bd_label_list
    
if __name__ == '__main__':
    device = 'cuda:0'
    labeled_x = torch.rand(30, 1, 28, 28).to(device) 
    labels = torch.randint(0, 10, (30,))
    labeled_y = torch.nn.functional.one_hot(labels,num_classes=10).float().to('cuda')
    # print(labeled_x)
    # print(labeled_y)
    patch_mask_path = '../resource/blended/hello_kitty.jpeg'
    preprocess = get_preprocess_function('cifar10', device)
    # generate_poisoned_samples('badnet', labeled_x, labeled_y, patch_mask_path=patch_mask_path, preprocess=preprocess, device=device)
    generate_poisoned_samples('blended', labeled_x, labeled_y, patch_mask_path=patch_mask_path, preprocess=preprocess, device=device)

