from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np
import random
import os
from PIL import Image
from einops.layers.torch import Rearrange
from scipy.ndimage.morphology import binary_dilation
from torch.utils.data import Dataset
from torchvision import transforms
from scipy import ndimage
from utils import *
from typing import List, Tuple # , Dict


# ===== normalize over the dataset 
def dataset_normalized(imgs):
    imgs_normalized = np.empty(imgs.shape)
    imgs_std = np.std(imgs)
    imgs_mean = np.mean(imgs)
    imgs_normalized = (imgs-imgs_mean)/imgs_std
    for i in range(imgs.shape[0]):
        imgs_normalized[i] = ((imgs_normalized[i] - np.min(imgs_normalized[i])) / \
                              (np.max(imgs_normalized[i])-np.min(imgs_normalized[i])))*255

    # imgs_normalized = (imgs - np.min(imgs)) / (np.max(imgs) - np.min(imgs))
    return imgs_normalized


## Temporary
class isic_loader(Dataset):
    """ dataset class for Brats datasets
    """
    def __init__(self, path_Data, train = True, Test = False, logger = None):
        super(isic_loader, self)
        self.train = train
        log_info = logger.info if logger else print
        
        log_info("Start reading data from " + path_Data)

        if train:
            self.data = np.load(path_Data+'data_train.npy')
            self.mask = np.load(path_Data+'mask_train.npy')
            log_info("Training data statistics:")
            log_info(f"Range: {self.data.min():.3f} to {self.data.max():.3f}")
            log_info(f"Mean: {self.data.mean():.3f}")
            log_info(f"Std: {self.data.std():.3f}")                  
        
        else:
          if Test:
            self.data = np.load(path_Data+'data_test.npy')
            self.mask = np.load(path_Data+'mask_test.npy')
          else:
            self.data = np.load(path_Data+'data_val.npy')
            self.mask = np.load(path_Data+'mask_val.npy')          
        
        log_info(f"Mode train = {train}, shape = {self.data.shape}")
        print(f"Mode train = {train}, shape = {self.data.shape}")
        self.data = dataset_normalized(self.data)
        log_info(f"Image Range after normalization: {self.data.min():.3f} to {self.data.max():.3f}")
        
        self.mask = np.expand_dims(self.mask, axis=3)
        self.mask = self.mask/255.
        log_info(f"Mask Unique values: {np.unique(self.mask)}")

    def __getitem__(self, indx):
        img = self.data[indx]
        seg = self.mask[indx]

        if torch.isnan(torch.tensor(img)).any():
            print(f"NaN found in image {indx}")
        if torch.isnan(torch.tensor(seg)).any():
            print(f"NaN found in mask {indx}")

        if self.train:
            if random.random() > 0.5:
                img, seg = self.random_rot_flip(img, seg)
            if random.random() > 0.5:
                img, seg = self.random_rotate(img, seg)
        
        seg = torch.tensor(seg.copy())
        img = torch.tensor(img.copy())
        img = img.permute( 2, 0, 1)
        seg = seg.permute( 2, 0, 1)

        return img, seg
    
    def random_rot_flip(self,image, label):
        k = np.random.randint(0, 4)
        image = np.rot90(image, k)
        label = np.rot90(label, k)
        axis = np.random.randint(0, 2)
        image = np.flip(image, axis=axis).copy()
        label = np.flip(label, axis=axis).copy()
        return image, label
    
    def random_rotate(self,image, label):
        angle = np.random.randint(20, 80)
        image = ndimage.rotate(image, angle, order=0, reshape=False)
        label = ndimage.rotate(label, angle, order=0, reshape=False)
        return image, label


               
    def __len__(self):
        return len(self.data)

class WaterSegLoader(Dataset):
    def __init__(self, 
                 path_Data: str,
                 train: bool = True,
                 Test: bool = False,
                 img_size: Tuple[int, int] = (256, 256),
                 extra_features: List[str] = ['ndwi', 'fft'],
                 logger=None):
        """
        Args:
            path_Data: 資料路徑
            train: 是否為訓練模式
            test: 是否為測試模式
            img_size: 圖片大小
            extra_features: 要使用的額外特徵列表
                可選項: ['ndwi', 'fft', 'gabor', 'dog', 'gray']
            logger: 紀錄器
        """
        super().__init__()
        self.train = train
        self.img_size = img_size
        self.log_info = logger.info if logger else print
        self.extra_features = extra_features
        
        # 載入資料
        self.log_info(f"Loading data from {path_Data}")
        if train:
            self.data = np.load(path_Data+'data_train.npy')
            self.mask = np.load(path_Data+'mask_train.npy')
        else:
            if Test:
                self.data = np.load(path_Data+'data_test.npy')
                self.mask = np.load(path_Data+'mask_test.npy')
            else:
                self.data = np.load(path_Data+'data_val.npy')
                self.mask = np.load(path_Data+'mask_val.npy')
        
        # 資料正規化和前處理
        self._preprocess_data()
        
        # 生成額外特徵
        if extra_features:
            self.extra_channels = self._generate_extra_channels()
            self.log_info(f"Generated {self.extra_channels.shape[-1]} extra channels")
        else:
            self.extra_channels = None
            
    def _preprocess_data(self):
        """資料預處理"""
        # 正規化原始圖片
        self.data = self._normalize_data(self.data)
        self.log_info(f"Image shape: {self.data.shape}")
        
        # 處理遮罩
        self.mask = np.expand_dims(self.mask, axis=3)
        self.mask = self.mask/255.
        
    def _normalize_data(self, imgs):
        """正規化方法"""
        imgs_normalized = np.empty(imgs.shape)
        imgs_std = np.std(imgs)
        imgs_mean = np.mean(imgs)
        imgs_normalized = (imgs-imgs_mean)/imgs_std
        for i in range(imgs.shape[0]):
            imgs_normalized[i] = ((imgs_normalized[i] - np.min(imgs_normalized[i])) / \
                                (np.max(imgs_normalized[i])-np.min(imgs_normalized[i])))*255
        return imgs_normalized

    def _normalize_channel(self, channel):
        """標準化單一通道"""
        # Z-score 標準化
        std = np.std(channel)
        mean = np.mean(channel)
        if std != 0:
            channel = (channel - mean) / std
        
        # Min-max 縮放到 [0, 1]
        min_val = np.min(channel)
        max_val = np.max(channel)
        if max_val != min_val:
            channel = (channel - min_val) / (max_val - min_val)
        
        return channel

    def _generate_extra_channels(self):
        """生成額外特徵通道"""
        n_samples = len(self.data)
        extra_channels_list = []
        
        for img in self.data:
            current_channels = []
            
            # 轉換為灰度圖供後續使用
            gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            
            # 根據設定生成不同特徵
            for feature in self.extra_features:
                if feature == 'ndwi':
                    # 水體指數
                    R, G = img[:,:,0], img[:,:,1]
                    ndwi = (G - R) / (G + R + 1e-6)
                    ndwi = (ndwi - ndwi.min()) / (ndwi.max() - ndwi.min() + 1e-6)
                    current_channels.append(ndwi)
                    
                elif feature == 'fft':
                    # FFT 頻譜特徵
                    f = np.fft.fft2(gray)
                    fshift = np.fft.fftshift(f)
                    magnitude_spectrum = np.log1p(np.abs(fshift))
                    magnitude_spectrum = (magnitude_spectrum - magnitude_spectrum.min()) / \
                                      (magnitude_spectrum.max() - magnitude_spectrum.min())
                    current_channels.append(magnitude_spectrum)
                    
                elif feature == 'gabor':
                    # Gabor 紋理特徵
                    theta = 45  # 選擇一個主要方向
                    kernel = cv2.getGaborKernel((21, 21), sigma=5, theta=theta*np.pi/180,
                                              lambd=10, gamma=0.5, psi=0)
                    gabor = cv2.filter2D(gray, -1, kernel)
                    gabor = (gabor - gabor.min()) / (gabor.max() - gabor.min())
                    current_channels.append(gabor)
                    
                elif feature == 'dog':
                    # Difference of Gaussian
                    g1 = cv2.GaussianBlur(gray, (0, 0), 1)
                    g2 = cv2.GaussianBlur(gray, (0, 0), 3)
                    dog = (g1 - g2)
                    dog = (dog - dog.min()) / (dog.max() - dog.min())
                    current_channels.append(dog)
                    
                elif feature == 'gray':
                    # 灰度圖
                    gray_norm = gray / 255.0
                    current_channels.append(gray_norm)
            
            # 堆疊當前圖片的所有特徵通道
            extra_channels_list.append(np.stack(current_channels, axis=-1))
        
        # 整體標準化
        extra_channels = np.stack(extra_channels_list, axis=0)
        
        # 在整個資料集上進行標準化
        for c in range(extra_channels.shape[-1]):
            channel_data = extra_channels[..., c]
            extra_channels[..., c] = self._normalize_channel(channel_data)
        
        self.log_info("Extra channels statistics after normalization:")
        for i, feature in enumerate(self.extra_features):
            channel_data = extra_channels[..., i]
            self.log_info(f"{feature}: mean={channel_data.mean():.3f}, std={channel_data.std():.3f}, "
                        f"min={channel_data.min():.3f}, max={channel_data.max():.3f}")
        
        return extra_channels

    def __getitem__(self, idx):
        img = self.data[idx]
        mask = self.mask[idx]
        
        # 合併原始圖片和額外特徵（如果有的話）
        if self.extra_channels is not None:
            img = np.concatenate([img, self.extra_channels[idx]], axis=-1)
        
        # 資料增強（僅用於訓練）
        if self.train:
            if random.random() > 0.5:
                img, mask = self.random_rot_flip(img, mask)
            if random.random() > 0.5:
                img, mask = self.random_rotate(img, mask)
        
        # 轉換為 tensor
        img = torch.from_numpy(img.copy()).float().permute(2, 0, 1)
        mask = torch.from_numpy(mask.copy()).float().permute(2, 0, 1)
        
        return img, mask
    
    def random_rot_flip(self, img, mask):
        k = np.random.randint(0, 4)
        img = np.rot90(img, k)
        mask = np.rot90(mask, k)
        axis = np.random.randint(0, 2)
        img = np.flip(img, axis=axis).copy()
        mask = np.flip(mask, axis=axis).copy()
        return img, mask

    def random_rotate(self, img, mask):
        angle = np.random.randint(20, 80)
        img = ndimage.rotate(img, angle, order=0, reshape=False)
        mask = ndimage.rotate(mask, angle, order=0, reshape=False)
        return img, mask

    def __len__(self):
        return len(self.data)