# idea : the backdoor img and label transformation are aggregated here, which make selection with args easier.
import copy
import torch
import sys, logging
import imageio
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

from alalib.backdoor_attack.utils_mnist.bd_img_transform.lc import labelConsistentAttack
from alalib.backdoor_attack.utils_mnist.bd_img_transform.blended import blendedImageAttack
from alalib.backdoor_attack.utils_mnist.bd_img_transform.patch import AddMaskPatchTrigger, SimpleAdditiveTrigger
from alalib.backdoor_attack.utils_mnist.bd_img_transform.sig import sigTriggerAttack
from alalib.backdoor_attack.utils_mnist.bd_img_transform.SSBA import SSBA_attack_replace_version
from alalib.backdoor_attack.utils_mnist.bd_img_transform.ftrojann import ftrojann_version
from alalib.backdoor_attack.utils_mnist.bd_label_transform.backdoor_label_transform import *
from torchvision.transforms import Resize
from alalib.backdoor_attack.utils_mnist.bd_img_transform.ctrl import ctrl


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


def clip_image_lc(image: torch.Tensor, normalizer=None, target=None, image_serial_id=None):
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


class general_compose(object):
    def __init__(self, transform_list):
        self.transform_list = transform_list
    def __call__(self, img, *args, **kwargs):
        for transform, if_all in self.transform_list:
            if if_all == False:
                img = transform(img)
            else:
                img = transform(img, *args, **kwargs)
        return img

class convertNumpyArrayToFloat32(object):
    def __init__(self):
        pass
    def __call__(self, np_img_float32):
        return np_img_float32.astype(np.float32)
npToFloat32 = convertNumpyArrayToFloat32()

class clipAndConvertNumpyArrayToUint8(object):
    def __init__(self):
        pass
    def __call__(self, np_img_float32):
        return np.clip(np_img_float32, 0, 255).astype(np.uint8)
npClipAndToUint8 = clipAndConvertNumpyArrayToUint8()

def bd_attack_img_trans_generate(args):
    '''
    # idea : use args to choose which backdoor img transform you want
    :param args: args that contains parameters of backdoor attack
    :return: transform on img for backdoor attack in both train and test phase
    '''

    if args.attack in ['badnet',]:


        trans = transforms.Compose([
            transforms.Resize(args.img_size[:2]),  # (32, 32)
            np.array,
        ])
        trigger = trans(Image.open(args.patch_mask_path))
        trigger = np.transpose(trigger, (2,0,1))
    
        trigger, normalizer = args.preprocess(trigger)
        mask = torch.tensor(copy.deepcopy(trigger)).to(trigger.device)
        # mask = trigger.clone()
        # print('11111111111111',mask.shape)
        
        bd_transform = AddMaskPatchTrigger(
            trigger, mask
        )
        # train_bd_transform = general_compose([
        #     (transforms.Resize(args.img_size[:2]), False),
        #     (np.array, False),
        #     (bd_transform, True),
        #     (npClipAndToUint8,False),
        #     (Image.fromarray,False),
        # ])
        
        
        train_bd_transform = general_compose([
                (bd_transform, True),
                (lambda img: clip_image(img, normalizer), True),  # 使用 clip_image 进行裁剪
                # (npClipAndToUint8, False),
        ])

        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (bd_transform, True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
        # print(type(train_bd_transform))

    elif args.attack == 'blended':

        trans = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(args.img_size[:2]),  # (32, 32)
            # transforms.ToTensor()
            np.array,
        ])
        trigger = trans(imageio.imread(args.patch_mask_path))
        # trigger = np.transpose(trigger, (2,0,1))
        trigger = np.transpose(trigger, (2,0,1))
        trigger, normalizer = args.preprocess(trigger)
        # print(trigger)
        # print(trigger.shape)
        # print(torch.unique(trigger))
        train_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (blendedImageAttack(
            trigger,
            float(args.attack_train_blended_alpha)), True), # 0.1,
            (lambda img: clip_image(img, normalizer), True),
        ])

        test_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (blendedImageAttack(
            trigger,
            float(args.attack_train_blended_alpha)), True), # 0.1,
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])

    elif args.attack == 'sig':
        trans = sigTriggerAttack(
            delta=args.sig_delta,
            f=args.sig_f,
            preprocess = args.preprocess
        )
        train_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (trans, True),
            # (npClipAndToUint8,False),
            # (Image.fromarray,False),
        ])
        test_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (trans, True),
            # (npClipAndToUint8,False),
            # (Image.fromarray,False),
        ])

    elif args.attack == "double_cross":
        # Double-Cross (Vicarte et al., USENIX Sec'21). args.patch_mask_path is
        # interpreted as the path to a generator checkpoint saved by
        # alalib.backdoor_attack.double_cross.train.train_dc_generator.
        from alalib.backdoor_attack.double_cross.inject import load_dc_trigger

        train_trigger = load_dc_trigger(
            args.patch_mask_path,
            scale=getattr(args, "dc_train_scale_override", None),
            use_test_scale=False,
            trigger_seed=getattr(args, "dc_trigger_seed", 0),
            map_location=args.device,
        )
        test_trigger = load_dc_trigger(
            args.patch_mask_path,
            scale=getattr(args, "dc_test_scale_override", None),
            use_test_scale=True,
            trigger_seed=getattr(args, "dc_trigger_seed", 0),
            map_location=args.device,
        )
        train_bd_transform = general_compose([
            (train_trigger, True),
        ])
        test_bd_transform = general_compose([
            (test_trigger, True),
        ])

    elif args.attack in ['SSBA']:
        train_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SSBA_attack_replace_version(
                replace_images=np.load(args.attack_train_replace_imgs_path)  # '../data/cifar10_SSBA/train.npy'
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SSBA_attack_replace_version(
                replace_images=np.load(args.attack_test_replace_imgs_path)  # '../data/cifar10_SSBA/test.npy'
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
    elif args.attack in ['label_consistent']:
        add_trigger = labelConsistentAttack(reduced_amplitude=args.reduced_amplitude, normalizer=args.normalizer, device=args.device)
        add_trigger_func = add_trigger.poison_from_indices
        train_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (SSBA_attack_replace_version(
                replace_images=torch.tensor(np.load(args.attack_train_replace_imgs_path),dtype=torch.float32).to(args.device)  # '../data/cifar10_SSBA/train.npy'
            ), True),
            (add_trigger_func, False),
            # (lambda img: clip_image(img, normalizer), True),
        ])
        test_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            # (SSBA_attack_replace_version(
            #     replace_images=np.load(args.attack_test_replace_imgs_path)  # '../data/cifar10_SSBA/test.npy'
            # ), True),
            (add_trigger_func, False),
            # (npClipAndToUint8,False),
            # (Image.fromarray,False),
        ])

    elif args.attack == 'lowFrequency':

        triggerArray = np.load(args.lowFrequencyPatternPath)

        if len(triggerArray.shape) == 4:
            logging.info("Get lowFrequency trigger with 4 dimension, take the first one")
            triggerArray = triggerArray[0]
        elif len(triggerArray.shape) == 3:
            pass
        elif len(triggerArray.shape) == 2:
            triggerArray =  np.stack((triggerArray,)*3, axis=-1)
        else:
            raise ValueError("lowFrequency trigger shape error, should be either 2 or 3 or 4")

        logging.info("Load lowFrequency trigger with shape {}".format(triggerArray.shape))

        train_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SimpleAdditiveTrigger(
                trigger_array = triggerArray,
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])

        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SimpleAdditiveTrigger(
                trigger_array = triggerArray,
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])
    elif args.attack == "ctrl":
        train_bd_transform = ctrl(args, train=True)
        test_bd_transform = ctrl(args, train=False)

    elif args.attack == "ftrojann":
        bd_transform = ftrojann_version(YUV=args.YUV, channel_list=args.channel_list, window_size=args.window_size, magnitude=args.magnitude, pos_list=args.pos_list)

        train_bd_transform = general_compose(
            [
                # (transforms.Resize(args.img_size[:2]), False),
                # (np.array, False),
                (bd_transform, False),
            ]
        )

        test_bd_transform = general_compose(
            [
                # (transforms.Resize(args.img_size[:2]), False),
                # (np.array, False),
                (bd_transform, False),
            ]
        )

    return train_bd_transform, test_bd_transform

def bd_attack_label_trans_generate(args):
    '''
    # idea : use args to choose which backdoor label transform you want
    from args generate backdoor label transformation

    '''
    if args.attack_label_trans == 'all2one':
        target_label = int(args.attack_target)
        bd_label_transform = AllToOne_attack(target_label)
    elif args.attack_label_trans == 'all2all':
        bd_label_transform = AllToAll_shiftLabelAttack(
            int(1 if "attack_label_shift_amount" not in args.__dict__ else args.attack_label_shift_amount), int(args.num_classes)
        )

    return bd_label_transform


def bd_attack_img_trans_generate_only_trigger(args):
    '''
    # idea : use args to choose which backdoor img transform you want
    :param args: args that contains parameters of backdoor attack
    :return: transform on img for backdoor attack in both train and test phase
    '''

    if args.attack in ['badnet',]:


        trans = transforms.Compose([
            transforms.Resize(args.img_size[:2]),  # (32, 32)
            np.array,
        ])
        trigger = trans(Image.open(args.patch_mask_path))
        trigger = np.transpose(trigger, (2,0,1))
    
        trigger, normalizer = args.preprocess(trigger)
        mask = torch.tensor(copy.deepcopy(trigger)).to(trigger.device)
        # mask = trigger.clone()
        # print('11111111111111',mask.shape)
        
        bd_transform = AddMaskPatchTrigger(
            trigger, mask
        )
        # train_bd_transform = general_compose([
        #     (transforms.Resize(args.img_size[:2]), False),
        #     (np.array, False),
        #     (bd_transform, True),
        #     (npClipAndToUint8,False),
        #     (Image.fromarray,False),
        # ])
        
        
        train_bd_transform = general_compose([
                (bd_transform, True),
                (lambda img: clip_image(img, normalizer), True),  # 使用 clip_image 进行裁剪
                # (npClipAndToUint8, False),
        ])

        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (bd_transform, True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
        # print(type(train_bd_transform))

    elif args.attack == 'blended':

        trans = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(args.img_size[:2]),  # (32, 32)
            # transforms.ToTensor()
            np.array,
        ])
        trigger = trans(imageio.imread(args.patch_mask_path))
        # trigger = np.transpose(trigger, (2,0,1))
        trigger = np.transpose(trigger, (2,0,1))
        trigger, normalizer = args.preprocess(trigger)
        # print(trigger)
        # print(trigger.shape)
        # print(torch.unique(trigger))
        train_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (blendedImageAttack(
            trigger,
            float(args.attack_train_blended_alpha)), True), # 0.1,
            (lambda img: clip_image(img, normalizer), True),
        ])

        test_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (blendedImageAttack(
            trigger,
            float(args.attack_train_blended_alpha)), True), # 0.1,
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])

    elif args.attack == 'sig':
        trans = sigTriggerAttack(
            delta=args.sig_delta,
            f=args.sig_f,
            preprocess = args.preprocess
        )
        train_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (trans, True),
            # (npClipAndToUint8,False),
            # (Image.fromarray,False),
        ])
        test_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (trans, True),
            # (npClipAndToUint8,False),
            # (Image.fromarray,False),
        ])

    elif args.attack == "double_cross":
        # Double-Cross (Vicarte et al., USENIX Sec'21). args.patch_mask_path is
        # interpreted as the path to a generator checkpoint saved by
        # alalib.backdoor_attack.double_cross.train.train_dc_generator.
        from alalib.backdoor_attack.double_cross.inject import load_dc_trigger

        train_trigger = load_dc_trigger(
            args.patch_mask_path,
            scale=getattr(args, "dc_train_scale_override", None),
            use_test_scale=False,
            trigger_seed=getattr(args, "dc_trigger_seed", 0),
            map_location=args.device,
        )
        test_trigger = load_dc_trigger(
            args.patch_mask_path,
            scale=getattr(args, "dc_test_scale_override", None),
            use_test_scale=True,
            trigger_seed=getattr(args, "dc_trigger_seed", 0),
            map_location=args.device,
        )
        train_bd_transform = general_compose([
            (train_trigger, True),
        ])
        test_bd_transform = general_compose([
            (test_trigger, True),
        ])

    elif args.attack in ['SSBA']:
        train_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SSBA_attack_replace_version(
                replace_images=np.load(args.attack_train_replace_imgs_path)  # '../data/cifar10_SSBA/train.npy'
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SSBA_attack_replace_version(
                replace_images=np.load(args.attack_test_replace_imgs_path)  # '../data/cifar10_SSBA/test.npy'
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
    elif args.attack in ['label_consistent']:
        add_trigger = labelConsistentAttack(reduced_amplitude=args.reduced_amplitude, normalizer=args.normalizer, device=args.device)
        add_trigger_func = add_trigger.poison_from_indices
        train_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            # (SSBA_attack_replace_version(
            #     replace_images=torch.tensor(np.load(args.attack_train_replace_imgs_path),dtype=torch.float32).to(args.device)  # '../data/cifar10_SSBA/train.npy'
            # ), True),
            (add_trigger_func, False),
            # (lambda img: clip_image(img, normalizer), True),
        ])
        test_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            # (SSBA_attack_replace_version(
            #     replace_images=np.load(args.attack_test_replace_imgs_path)  # '../data/cifar10_SSBA/test.npy'
            # ), True),
            (add_trigger_func, False),
            # (npClipAndToUint8,False),
            # (Image.fromarray,False),
        ])

    elif args.attack == 'lowFrequency':

        triggerArray = np.load(args.lowFrequencyPatternPath)

        if len(triggerArray.shape) == 4:
            logging.info("Get lowFrequency trigger with 4 dimension, take the first one")
            triggerArray = triggerArray[0]
        elif len(triggerArray.shape) == 3:
            pass
        elif len(triggerArray.shape) == 2:
            triggerArray =  np.stack((triggerArray,)*3, axis=-1)
        else:
            raise ValueError("lowFrequency trigger shape error, should be either 2 or 3 or 4")

        logging.info("Load lowFrequency trigger with shape {}".format(triggerArray.shape))

        train_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SimpleAdditiveTrigger(
                trigger_array = triggerArray,
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])

        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SimpleAdditiveTrigger(
                trigger_array = triggerArray,
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])
    elif args.attack == "ctrl":
        train_bd_transform = ctrl(args, train=True)
        test_bd_transform = ctrl(args, train=False)

    elif args.attack == "ftrojann":
        bd_transform = ftrojann_version(YUV=args.YUV, channel_list=args.channel_list, window_size=args.window_size, magnitude=args.magnitude, pos_list=args.pos_list)

        train_bd_transform = general_compose(
            [
                # (transforms.Resize(args.img_size[:2]), False),
                # (np.array, False),
                (bd_transform, False),
            ]
        )

        test_bd_transform = general_compose(
            [
                # (transforms.Resize(args.img_size[:2]), False),
                # (np.array, False),
                (bd_transform, False),
            ]
        )

    return train_bd_transform, test_bd_transform


def bd_attack_img_trans_generate_only_replace(args):
    '''
    # idea : use args to choose which backdoor img transform you want
    :param args: args that contains parameters of backdoor attack
    :return: transform on img for backdoor attack in both train and test phase
    '''

    if args.attack in ['badnet',]:


        trans = transforms.Compose([
            transforms.Resize(args.img_size[:2]),  # (32, 32)
            np.array,
        ])
        trigger = trans(Image.open(args.patch_mask_path))
        trigger = np.transpose(trigger, (2,0,1))
    
        trigger, normalizer = args.preprocess(trigger)
        mask = torch.tensor(copy.deepcopy(trigger)).to(trigger.device)
        # mask = trigger.clone()
        # print('11111111111111',mask.shape)
        
        bd_transform = AddMaskPatchTrigger(
            trigger, mask
        )
        # train_bd_transform = general_compose([
        #     (transforms.Resize(args.img_size[:2]), False),
        #     (np.array, False),
        #     (bd_transform, True),
        #     (npClipAndToUint8,False),
        #     (Image.fromarray,False),
        # ])
        
        
        train_bd_transform = general_compose([
                (bd_transform, True),
                (lambda img: clip_image(img, normalizer), True),  # 使用 clip_image 进行裁剪
                # (npClipAndToUint8, False),
        ])

        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (bd_transform, True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
        # print(type(train_bd_transform))

    elif args.attack == 'blended':

        trans = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(args.img_size[:2]),  # (32, 32)
            # transforms.ToTensor()
            np.array,
        ])
        trigger = trans(imageio.imread(args.patch_mask_path))
        # trigger = np.transpose(trigger, (2,0,1))
        trigger = np.transpose(trigger, (2,0,1))
        trigger, normalizer = args.preprocess(trigger)
        # print(trigger)
        # print(trigger.shape)
        # print(torch.unique(trigger))
        train_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (blendedImageAttack(
            trigger,
            float(args.attack_train_blended_alpha)), True), # 0.1,
            (lambda img: clip_image(img, normalizer), True),
        ])

        test_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (blendedImageAttack(
            trigger,
            float(args.attack_train_blended_alpha)), True), # 0.1,
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])

    elif args.attack == 'sig':
        trans = sigTriggerAttack(
            delta=args.sig_delta,
            f=args.sig_f,
        )
        train_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (trans, True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (trans, True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])

    elif args.attack == "double_cross":
        # Double-Cross (Vicarte et al., USENIX Sec'21). args.patch_mask_path is
        # interpreted as the path to a generator checkpoint saved by
        # alalib.backdoor_attack.double_cross.train.train_dc_generator.
        from alalib.backdoor_attack.double_cross.inject import load_dc_trigger

        train_trigger = load_dc_trigger(
            args.patch_mask_path,
            scale=getattr(args, "dc_train_scale_override", None),
            use_test_scale=False,
            trigger_seed=getattr(args, "dc_trigger_seed", 0),
            map_location=args.device,
        )
        test_trigger = load_dc_trigger(
            args.patch_mask_path,
            scale=getattr(args, "dc_test_scale_override", None),
            use_test_scale=True,
            trigger_seed=getattr(args, "dc_trigger_seed", 0),
            map_location=args.device,
        )
        train_bd_transform = general_compose([
            (train_trigger, True),
        ])
        test_bd_transform = general_compose([
            (test_trigger, True),
        ])

    elif args.attack in ['SSBA']:
        train_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SSBA_attack_replace_version(
                replace_images=np.load(args.attack_train_replace_imgs_path)  # '../data/cifar10_SSBA/train.npy'
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SSBA_attack_replace_version(
                replace_images=np.load(args.attack_test_replace_imgs_path)  # '../data/cifar10_SSBA/test.npy'
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray,False),
        ])
    elif args.attack in ['label_consistent']:
        add_trigger = labelConsistentAttack(reduced_amplitude=args.reduced_amplitude, normalizer=args.normalizer, device=args.device)
        add_trigger_func = add_trigger.poison_from_indices
        train_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            (SSBA_attack_replace_version(
                replace_images=torch.tensor(np.load(args.attack_train_replace_imgs_path),dtype=torch.float32).to(args.device)  # '../data/cifar10_SSBA/train.npy'
            ), True),
            # (add_trigger_func, False),
            # (lambda img: clip_image(img, normalizer), True),
        ])
        test_bd_transform = general_compose([
            # (transforms.Resize(args.img_size[:2]), False),
            # (np.array, False),
            # (SSBA_attack_replace_version(
            #     replace_images=np.load(args.attack_test_replace_imgs_path)  # '../data/cifar10_SSBA/test.npy'
            # ), True),
            (add_trigger_func, False),
            # (npClipAndToUint8,False),
            # (Image.fromarray,False),
        ])

    elif args.attack == 'lowFrequency':

        triggerArray = np.load(args.lowFrequencyPatternPath)

        if len(triggerArray.shape) == 4:
            logging.info("Get lowFrequency trigger with 4 dimension, take the first one")
            triggerArray = triggerArray[0]
        elif len(triggerArray.shape) == 3:
            pass
        elif len(triggerArray.shape) == 2:
            triggerArray =  np.stack((triggerArray,)*3, axis=-1)
        else:
            raise ValueError("lowFrequency trigger shape error, should be either 2 or 3 or 4")

        logging.info("Load lowFrequency trigger with shape {}".format(triggerArray.shape))

        train_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SimpleAdditiveTrigger(
                trigger_array = triggerArray,
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])

        test_bd_transform = general_compose([
            (transforms.Resize(args.img_size[:2]), False),
            (np.array, False),
            (SimpleAdditiveTrigger(
                trigger_array = triggerArray,
            ), True),
            (npClipAndToUint8,False),
            (Image.fromarray, False),
        ])
    elif args.attack == "ctrl":
        train_bd_transform = ctrl(args, train=True)
        test_bd_transform = ctrl(args, train=False)

    elif args.attack == "ftrojann":
        bd_transform = ftrojann_version(YUV=args.YUV, channel_list=args.channel_list, window_size=args.window_size, magnitude=args.magnitude, pos_list=args.pos_list)

        train_bd_transform = general_compose(
            [
                (transforms.Resize(args.img_size[:2]), False),
                (np.array, False),
                (bd_transform, False),
            ]
        )

        test_bd_transform = general_compose(
            [
                (transforms.Resize(args.img_size[:2]), False),
                (np.array, False),
                (bd_transform, False),
            ]
        )

    return train_bd_transform, test_bd_transform