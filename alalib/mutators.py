from __future__ import print_function
import sys
import cv2
import numpy as np
import random
import time
import copy

PIXEL_MIN = -2.4291
PIXEL_MAX = 2.7537
PIXEL_RANGE = PIXEL_MAX - PIXEL_MIN

class Mutators():
    @staticmethod
    def image_translation(img, param):
        rows, cols, ch = img.shape
        M = np.float32([[1, 0, param], [0, 1, param]])
        dst = cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)
        return dst

    @staticmethod
    def image_scale(img, param):
        rows, cols, ch = img.shape
        res = cv2.resize(img, None, fx=param, fy=param, interpolation=cv2.INTER_CUBIC)
        y, x, z = res.shape
        if param > 1:
            startx = x // 2 - cols // 2
            starty = y // 2 - rows // 2
            return res[starty:starty + rows, startx:startx + cols]
        elif param < 1:
            sty = (rows - y) // 2
            stx = (cols - x) // 2
            return np.pad(res, [(sty, rows - y - sty), (stx, cols - x - stx), (0, 0)],
                          mode='constant', constant_values=PIXEL_MIN)
        return res

    @staticmethod
    def image_shear(img, param):
        rows, cols, ch = img.shape
        factor = -param
        M = np.float32([[1, factor, 0], [0, 1, 0]])
        dst = cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)
        return dst

    @staticmethod
    def image_rotation(img, param):
        rows, cols, ch = img.shape
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), param, 1)
        dst = cv2.warpAffine(img, M, (cols, rows), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
        return dst

    @staticmethod
    def image_contrast(img, param):
        return np.clip(img * param, PIXEL_MIN, PIXEL_MAX)

    @staticmethod
    def image_brightness(img, param):
        return np.clip(img + param, PIXEL_MIN, PIXEL_MAX)

    @staticmethod
    def image_blur(img, param):
        if param == 1:
            return cv2.blur(img, (3, 3))
        elif param == 2:
            return cv2.blur(img, (4, 4))
        elif param == 3:
            return cv2.blur(img, (5, 5))
        elif param == 4:
            return cv2.GaussianBlur(img, (3, 3), 0)
        elif param == 5:
            return cv2.GaussianBlur(img, (5, 5), 0)
        elif param == 6:
            return cv2.GaussianBlur(img, (7, 7), 0)
        elif param == 7:
            return cv2.medianBlur(img, 3)
        elif param == 8:
            return cv2.medianBlur(img, 5)
        elif param == 9:
            return cv2.bilateralFilter(img, 6, 50, 50)
        return img

    @staticmethod
    def image_pixel_change(img, param):
        img_shape = img.shape
        img1d = img.flatten()
        indices = np.random.randint(0, len(img1d), param)
        for i in indices:
            img1d[i] = np.random.uniform(PIXEL_MIN, PIXEL_MAX)
        return img1d.reshape(img_shape)

    @staticmethod
    def image_noise(img, param):
        if param == 1:
            noise = np.random.normal(0, 0.1 * PIXEL_RANGE, img.shape)
            return np.clip(img + noise, PIXEL_MIN, PIXEL_MAX)
        elif param == 2:
            out = img.copy()
            amount = 0.004
            num_salt = int(amount * img.size * 0.5)
            coords = [np.random.randint(0, i, num_salt) for i in img.shape]
            out[tuple(coords)] = PIXEL_MAX
            num_pepper = int(amount * img.size * 0.5)
            coords = [np.random.randint(0, i, num_pepper) for i in img.shape]
            out[tuple(coords)] = PIXEL_MIN
            return out
        elif param == 3:
            noise = np.random.randn(*img.shape) * 0.1
            return np.clip(img + img * noise, PIXEL_MIN, PIXEL_MAX)
        return img

    transformations = [
        image_translation, image_scale, image_shear, image_rotation,
        image_contrast, image_brightness, image_blur, image_pixel_change, image_noise
    ]

    params = [
        list(np.linspace(-3, 3, 7)),                          # image_translation
        [0.7, 0.8, 0.9, 1.0, 1.1],                            # image_scale
        list(np.linspace(-0.5, 0.5, 11)),                     # image_shear
        list(range(-45, 45)),                                 # image_rotation
        list(np.linspace(0.8, 1.2, 9)),                       # image_contrast
        list(np.linspace(-0.5, 0.5, 9)),                      # image_brightness
        list(range(1,7)),                                   # image_blur
        list(range(1, 10)),                                   # image_pixel_change
        [1, 2, 3]                                             # image_noise
    ]

    classA = [7, 8]
    classB = [4, 5, 6]

    @staticmethod
    def mutate_one(ref_img, img, cl, l0_ref, linf_ref, try_num=50):
        x, y, z = img.shape
        a = 0.02
        b = 0.5  # max pixel delta allowed (L∞)

        l0 = int(a * x * y * z)
        l_infinity = b  # used directly for floating-point pixel differences

        ori_shape = ref_img.shape
        for _ in range(try_num):
            random.seed(time.time())
            if cl == 0:
                tid = random.choice(Mutators.classA + Mutators.classB)
            else:
                tid = random.choice(Mutators.classA)

            transformation = Mutators.transformations[tid]
            param = random.choice(Mutators.params[tid])
            img_new = transformation(copy.deepcopy(img), param)
            img_new = np.clip(img_new, PIXEL_MIN, PIXEL_MAX).reshape(ori_shape)

            if tid in Mutators.classA:
                sub = ref_img - img_new
                l0_delta = np.sum(np.abs(sub) > 1e-6)
                linf_delta = np.max(np.abs(sub))
                if l0_delta < l0 or linf_delta < l_infinity:
                    return ref_img, img_new, cl, 1, l0_delta, linf_delta
            else:
                ref_img = transformation(copy.deepcopy(ref_img), param)
                ref_img = np.clip(ref_img, PIXEL_MIN, PIXEL_MAX).reshape(ori_shape)
                return ref_img, img_new, 1, 1, l0_ref, linf_ref

        return ref_img, img, cl, 0, l0_ref, linf_ref

    @staticmethod
    def mutate_without_limitation(ref_img):

        tid = random.sample(Mutators.classA + Mutators.classB, 1)[0]
        transformation = Mutators.transformations[tid]
        ori_shape = ref_img.shape
        params = Mutators.params[tid]
        param = random.sample(params, 1)[0]
        img_new = transformation(ref_img, param)
        img_new = img_new.reshape(ori_shape)
        return img_new
    @staticmethod
    #Algorithm 2
    def image_random_mutate(seed, batch_num):

        test = np.load(seed.fname)
        ref_img = test[0]
        img = test[1]
        cl = seed.clss
        ref_batches = []
        batches = []
        cl_batches = []
        l0_ref_batches = []
        linf_ref_batches = []
        label_batches = []
        
        for i in range(batch_num):
            ref_out, img_out, cl_out, changed, l0_ref, linf_ref = Mutators.mutate_one(ref_img, img, cl, seed.l0_ref, seed.linf_ref)
            if changed:
                ref_batches.append(ref_out)
                batches.append(img_out)
                cl_batches.append(cl_out)
                l0_ref_batches.append(l0_ref)
                linf_ref_batches.append(linf_ref)
                label_batches.append(seed.ground_truth)
        return np.asarray(ref_batches), np.asarray(batches), cl_batches, l0_ref_batches, linf_ref_batches, label_batches

    def image_random_mutate_mmd(seed, seed_num):

        clusters_seed = np.load(seed.fname, allow_pickle=True)
        # print("clusters_seed shape {} (mutators.py)".format(clusters_seed.shape)) #--debug--
        # print("fname {} (mutators.py)".format(seed.fname)) #--debug--

        if len(clusters_seed) == 1:
            test = clusters_seed[0]
        else:
            test = clusters_seed[seed_num]
            
           
        ref_img = test[0]
        img = test[1]
        cl = seed.clss
        
        ref_batches = []
        batches = []
        cl_batches = []
        l0_ref_batches = []
        linf_ref_batches = []
        label_batches = []
        
       
        ref_out, img_out, cl_out, changed, l0_ref, linf_ref = Mutators.mutate_one(ref_img, img, cl, seed.l0_ref, seed.linf_ref)
        
        ref_batches.append(ref_out)
        batches.append(img_out)
        cl_batches.append(cl_out)
        l0_ref_batches.append(l0_ref)
        linf_ref_batches.append(linf_ref)
        label_batches.append(seed.ground_truth)
        
        return np.asarray(ref_batches), np.asarray(batches), cl_batches, l0_ref_batches, linf_ref_batches, label_batches

    # 对输入的图像做一次随机的mutation
    def image_random_mutate_ga(seed):
        '''
        seed: 要突变的图像
        '''
        ref_img = copy.deepcopy(seed) # ref_img: 保留原图像，计算突变对图像的改变程度是否符合要求
        img = seed
        
        # batches中保存了突变后的图像，其他变量来自deephunter，可以不管
        ref_batches = []
        batches = []
        cl_batches = []
        l0_ref_batches = []
        linf_ref_batches = []        

        
        ref_out, img_out, cl_out, changed, l0_ref, linf_ref = Mutators.mutate_one(ref_img, img, 0, 0, 0)
        
        ref_batches.append(ref_out)
        batches.append(img_out)
        cl_batches.append(cl_out)
        l0_ref_batches.append(l0_ref)
        linf_ref_batches.append(linf_ref)
        # label_batches.append(seed.ground_truth)
        
        return np.asarray(batches) 
    
    @staticmethod
    #Algorithm 2
    def image_random_mutate(input_imgs):

        test = np.load(seed.fname)
        ref_img = test[0]
        img = test[1]
        cl = seed.clss
        ref_batches = []
        batches = []
        cl_batches = []
        l0_ref_batches = []
        linf_ref_batches = []
        label_batches = []
        
        for i in range(batch_num):
            ref_out, img_out, cl_out, changed, l0_ref, linf_ref = Mutators.mutate_one(ref_img, img, 0, 0, 0)
            if changed:
                ref_batches.append(ref_out)
                batches.append(img_out)
                cl_batches.append(cl_out)
                l0_ref_batches.append(l0_ref)
                linf_ref_batches.append(linf_ref)
                label_batches.append(seed.ground_truth)
        return np.asarray(ref_batches), np.asarray(batches), cl_batches, l0_ref_batches, linf_ref_batches, label_batches

if __name__ == '__main__':
    print("main Test.")
