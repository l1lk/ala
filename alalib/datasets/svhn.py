import torch
from torch.utils.data import Dataset
import torchvision
from torchvision import transforms
from alalib.core_base.data import BaseDataset, postprocess_torch_dataset_svhn, convert_to_channel_first, subsample_data

class Svhn(BaseDataset):
    def __init__(self, cache_folder:str, config:dict, pool_rng, encoded:bool,
                 data_file="svhn_al.pt",):
        super().__init__(cache_folder, config, pool_rng, encoded, data_file)


    def _download_data(self, target_to_one_hot=True, test_data_fraction=0.5):
        # train = torchvision.datasets.CIFAR10(root=self.cache_folder, train=True, download=True)
        # test = torchvision.datasets.CIFAR10(root=self.cache_folder, train=False, download=True)
        train = torchvision.datasets.SVHN(root=self.cache_folder, split='train', download=True)
        test = torchvision.datasets.SVHN(root=self.cache_folder, split='test', download=True)

        x_train, self.y_train, x_test, y_test = postprocess_torch_dataset_svhn(train, test)
        x_test, self.y_test = subsample_data(x_test, y_test, test_data_fraction, self.pool_rng)
        # self.x_train, self.x_test = convert_to_channel_first(x_train, x_test)
        self.x_train, self.x_test = x_train, x_test
        # normalize pixel values from [0..255] to [0..1]
        high = 255.0
        self.x_train = self.x_train / high
        self.x_test = self.x_test / high
        self._convert_data_to_tensors()
        normalizer = transforms.Compose( [transforms.Normalize((0.4377, 0.4438, 0.4728), (0.198, 0.201, 0.197))] )
        print(self.x_test.shape)
        print(self.x_test.dtype)
        self.x_test = normalizer(self.x_test)
        self.x_train = normalizer(self.x_train)
        print("Download successful")

    def load_pretext_data(self)->tuple[Dataset, Dataset]:
        # train_dataset = torchvision.datasets.CIFAR10(root=self.cache_folder, train=True, download=True)
        # val_dataset = torchvision.datasets.CIFAR10(root=self.cache_folder, train=False, download=True)
        train_dataset = torchvision.datasets.SVHN(root=self.cache_folder, split='train', download=True)
        val_dataset = torchvision.datasets.SVHN(root=self.cache_folder, split='test', download=True)
        train_dataset.targets = torch.Tensor(train_dataset.targets).int()
        val_dataset.targets = torch.Tensor(val_dataset.targets).int()
        return (train_dataset, val_dataset)

    def get_pretext_transforms(self, config:dict)->transforms.Compose:
        return transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),  # 可选
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.4377, 0.4438, 0.4728], std=[0.198, 0.201, 0.197])
            ])

    def get_pretext_validation_transforms(self, config:dict)->transforms.Compose:
        return transforms.Compose([
                # transforms.CenterCrop(32),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.4377, 0.4438, 0.4728], std=[0.198, 0.201, 0.197])
            ])

    def get_meta_data(self) ->str:
        s = super().get_meta_data() + '\n'
        s += "Source: TorchVision\n" \
             "Normalization: Linear between [-1..1]\n" \
             "Classifier: ResNet18"
        return s
    
    def length(self):
        return len(self.x_train)

