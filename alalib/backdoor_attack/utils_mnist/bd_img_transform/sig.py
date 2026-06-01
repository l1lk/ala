#This script is for Sig attack callable transform

'''
This code is based on https://github.com/bboylyg/NAD

The original license:
License CC BY-NC

The update include:
    1. change to callable object
    2. change the way of trigger generation, use the original formulation.

# idea : set the parameter in initialization, then when the object is called, it will use the add_trigger method to add trigger
'''
import copy
from typing import Union
import torch
import numpy as np
import torchvision.transforms as transforms
import os
from PIL import Image

def save_images(images, save_dir):
    """
    images: ndarray, shape (N,32,32,3), values in [0,255], float
    save_dir: str, directory to save images
    """
    os.makedirs(save_dir, exist_ok=True)

    for i in range(images.shape[0]):
        img = images[i]
        img = np.clip(img, 0, 255).astype(np.uint8)
        img_pil = Image.fromarray(img)
        img_pil.save(os.path.join(save_dir, f'image_{i}.png'))

def clip_image(image: torch.Tensor, normalizer=None):
    """
    计算每个通道的最小和最大可用值，并将图像的数值裁剪到可用范围。
    
    :param image: 输入图像，形状为 (C, H, W)，存储在 CUDA 上的 torch.Tensor
    :param normalizer: 一个 torchvision.transforms.Compose 对象，或者 None。
    :return: 裁剪后的图像（仍在 CUDA 上）
    """
    if normalizer is None:
        min_vals, max_vals = 0.0, 1.0  # 直接裁剪到 [0,1]
    else:
        # 提取 Normalize 变换的均值和标准差
        normalize_transform = next((t for t in normalizer.transforms if isinstance(t, transforms.Normalize)), None)
        if normalize_transform is None:
            raise ValueError("Provided normalizer does not contain a Normalize transform.")
        
        mean = torch.tensor(normalize_transform.mean, device=image.device).view(-1, 1, 1)
        std = torch.tensor(normalize_transform.std, device=image.device).view(-1, 1, 1)
        min_vals = (0 - mean) / std
        max_vals = (1 - mean) / std
    
    clipped_image = torch.clamp(image, min=min_vals, max=max_vals)
    
    return clipped_image

class sigTriggerAttack(object):
    """
    Implement paper:
    > Barni, M., Kallas, K., & Tondi, B. (2019).
    > A new Backdoor Attack in CNNs by training set corruption without label poisoning.
    > arXiv preprint arXiv:1902.11237
    superimposed sinusoidal backdoor signal with default parameters
    """
    def __init__(self,
                 delta : Union[int, float, complex, np.number, torch.Tensor] = 40,
                 f : Union[int, float, complex, np.number, torch.Tensor] =6,
                 preprocess=None
                 ) -> None:

        self.delta = delta
        self.f = f
        self.preprocess = preprocess

    def __call__(self, img, target = None, image_serial_id = None):
        return self.sigTrigger(img)


    def sigTrigger(self, img):
        # print(type(img))
        # print(img.shape)
        _img = img.detach().clone().cpu().permute(0, 2, 3, 1).numpy()
        pattern = np.zeros_like(_img)
        m = pattern.shape[1]
        for i in range(int(_img.shape[0])):
              for j in range(int(_img.shape[1])):
                    pattern[i, j] = self.delta * np.sin(2 * np.pi * j * self.f / m)
        # print(pattern)
        # print(pattern.shape)
        # print(np.unique(pattern))
        # print(pattern)
        # pattern = torch.from_numpy(pattern)
        # print(pattern[0])
        # print(pattern[1])
        # save_images(pattern+123,'saved_images_perturb')
        pattern = pattern.transpose(0, 3, 1, 2)
        pattern = torch.from_numpy(pattern).to(img.device)
        pattern = pattern / 255.0  # 归一化到 [0,1]
        # print(torch.unique(pattern))
        normalizer_std = transforms.Compose( [transforms.Normalize((0.), (1.))] )
        pattern = normalizer_std(pattern)
        # print(torch.unique(pattern))
        img = img + pattern
        normalizer = transforms.Compose( [transforms.Normalize((0.), (1.))] )
        img = clip_image(img, normalizer)
        # img = torch.clip(img, 0., 1.)
        # print(torch.unique(img))
        return img


