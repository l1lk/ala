from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from alalib.core_base.data import BaseDataset
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from alalib.classifiers.seeded_layers import SeededLinear
from alalib.classifiers.lstm import BiLSTMModel
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class LinearModel(nn.Module):
    def __init__(self, model_rng, input_size:int, num_classes:int, dropout=None):
        super().__init__()
        self.dropout = dropout
        self.out = SeededLinear(model_rng, input_size, num_classes)

    def _encode(self, x:Tensor)->Tensor:
        return x

    def forward(self, x:Tensor)->Tensor:
        if self.dropout is not None:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.out(x)
        return x


class DenseModel(nn.Module):
    def __init__(self, model_rng, input_size:int, num_classes:int, hidden_sizes:tuple, dropout=None, add_head=True):
        assert len(hidden_sizes) > 0
        super().__init__()
        self.dropout = dropout

        self.inpt = SeededLinear(model_rng, input_size, hidden_sizes[0])
        self.hidden = nn.ModuleList()
        for i in range(len(hidden_sizes)):
            self.hidden.append(SeededLinear(model_rng, hidden_sizes[max(0, i - 1)], hidden_sizes[i]))
        if add_head:
            self.out = SeededLinear(model_rng, hidden_sizes[-1], num_classes)

    def _encode(self, x:Tensor)->Tensor:
        """
        The split bewteen encoding and prediction is important for agents that use latent features from the
        classifier like Coreset
        """
        if len(x.size()) == 4:
            # Pretext SimCLR workaround
            x = x.squeeze()
        x = self.inpt(x)
        x = F.relu(x)
        if self.dropout is not None:
            x = F.dropout(x, self.dropout, training=self.training)
        for h_layer in self.hidden:
            x = h_layer(x)
            x = F.relu(x)
            if self.dropout is not None:
                x = F.dropout(x, self.dropout, training=self.training)
        return x

    def forward(self, x:Tensor)->Tensor:
        x = self._encode(x)
        if hasattr(self, "out"):
            x = self.out(x)
        return x


class MobileNetV2Wrapper(nn.Module):
    def __init__(self, model_rng, num_classes: int, dropout: float = None, add_head: bool = True):
        super().__init__()
        self.dropout = dropout
        self.add_head = add_head

        # Load pretrained MobileNetV2 base (no classifier)
        base = mobilenet_v2(weights=None)
        self.features = base.features  # this is a nn.Sequential
        base.features[0][0].stride = (1, 1) 
        self.feature_dim = base.last_channel  # usually 1280
        if add_head:
            self.dropout_layer = nn.Dropout(p=dropout) if dropout is not None else nn.Identity()
            self.out = SeededLinear(model_rng, self.feature_dim, num_classes)

    def _encode(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = x.mean([2, 3])  # Global average pooling
        return x

    def forward(self, x: Tensor) -> Tensor:
        x = self._encode(x)
        if self.add_head:
            x = self.dropout_layer(x)
            x = self.out(x)
        return x


class ConvolutionalModel(nn.Module):
    def __init__(self, input_size:Tuple[int], num_classes:int, hidden_sizes:Tuple[int]):
        assert len(hidden_sizes) > 0
        assert len(input_size) > 1 and len(input_size) < 4
        if len(input_size) == 2:
            print("found greyscale input. adding a color dimension for compatibility")
            input_size = (1, *input_size)
        super().__init__()

        self.inpt = nn.Conv2d(input_size[0], hidden_sizes[0], kernel_size=3)
        self.hidden = nn.ModuleList()
        for i in range(len(hidden_sizes)):
            self.hidden.append(nn.Conv2d(hidden_sizes[max(0, i - 1)], hidden_sizes[i], kernel_size=3))
        self.flatten = nn.Flatten()

        test_inpt = torch.zeros((1, *input_size))
        test_out = self._encode(test_inpt)

        self.out = nn.Linear(test_out.shape[-1], num_classes)

    def _encode(self, x:Tensor)->Tensor:
        """
        The split bewteen encoding and prediction is important for agents that use latent features from the
        classifier like Coreset
        """
        x = self.inpt(x)
        x = F.relu(x)
        for h_layer in self.hidden:
            x = h_layer(x)
            x = F.relu(x)
        x = self.flatten(x)
        return x

    def forward(self, x:Tensor)->Tensor:
        x = self._encode(x)
        x = self.out(x)
        return x

class LeNet5Wrapper(nn.Module):
    def __init__(self, model_rng, num_classes: int, dropout: float = None, add_head: bool = True):
        super().__init__()
        self.dropout = dropout
        self.add_head = add_head

        # Define LeNet-5 feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),  # (N,1,32,32) -> (N,6,28,28)
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),  # -> (N,6,14,14)
            nn.Conv2d(6, 16, kernel_size=5),  # -> (N,16,10,10)
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),  # -> (N,16,5,5)
            nn.Conv2d(16, 120, kernel_size=4),  # -> (N,120,1,1)
            nn.Tanh()
        )
        self.feature_dim = 120  # After conv layers

        if add_head:
            self.dropout_layer = nn.Dropout(p=dropout) if dropout is not None else nn.Identity()
            self.out = SeededLinear(model_rng, self.feature_dim, num_classes)

    def _encode(self, x: Tensor) -> Tensor:
        x = self.features(x)  # (N,120,1,1)
        x = x.view(x.size(0), -1)  # Flatten -> (N,120)
        return x

    def forward(self, x: Tensor) -> Tensor:
        x = self._encode(x)
        if self.add_head:
            x = self.dropout_layer(x)
            x = self.out(x)
        return x

class Fire(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand_channels):
        super(Fire, self).__init__()
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        self.squeeze_activation = nn.ReLU(inplace=True)
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand_channels, kernel_size=1)
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand_channels, kernel_size=3, padding=1)
        self.expand_activation = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.squeeze_activation(self.squeeze(x))
        return self.expand_activation(torch.cat([
            self.expand1x1(x),
            self.expand3x3(x)
        ], 1))

class SqueezeNetWrapper(nn.Module):
    def __init__(self, model_rng, num_classes: int, dropout: float = None, add_head: bool = True):
        super().__init__()
        self.dropout = dropout
        self.add_head = add_head

        # 输入为 (N, 1, 28, 28)
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),  # -> (N, 16, 28, 28)
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (N, 16, 14, 14)

            Fire(16, 8, 16),                        # -> (N, 32, 14, 14)
            Fire(32, 8, 16),                        # -> (N, 32, 14, 14)
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (N, 32, 7, 7)

            Fire(32, 8, 16),                        # -> (N, 32, 7, 7)
        )

        self.feature_dim = 32 * 7 * 7  # Flattened dim after conv: (N, 1568)

        if add_head:
            self.dropout_layer = nn.Dropout(p=dropout) if dropout is not None else nn.Identity()
            self.out = SeededLinear(model_rng, self.feature_dim, num_classes)

    def _encode(self, x: Tensor) -> Tensor:
        x = self.features(x)  # -> (N, 32, 7, 7)
        x = x.reshape(x.size(0), -1)  # Flatten -> (N, 1568)
        return x

    def forward(self, x: Tensor) -> Tensor:
        x = self._encode(x)
        if self.add_head:
            x = self.dropout_layer(x)
            x = self.out(x)
        return x

def construct_model(model_rng, dataset:BaseDataset, model_config:dict, add_head=True) -> Tuple[nn.Module, int]:
        '''
        Constructs the model by name and additional parameters
        Returns model and its output dim
        '''
        x_shape = dataset.x_shape
        n_classes = dataset.n_classes
        model_type = model_config["type"].lower()
        dropout = model_config["dropout"] if "dropout" in model_config else None
        if model_type == "linear":
            return LinearModel(model_rng, x_shape[-1], n_classes, dropout), \
                   n_classes
        elif model_type == 'lenet5':
            return LeNet5Wrapper(model_rng=model_rng, 
                                 num_classes=n_classes,
                                 dropout=dropout,
                                 add_head=add_head), \
                                 n_classes if add_head else 120
        elif model_type == 'squeezenet':
            return SqueezeNetWrapper(model_rng=model_rng,
                                     num_classes=n_classes,
                                     dropout=dropout,
                                     add_head=add_head), \
                                     n_classes if add_head else 1568
        elif model_type == "resnet18":
            from alalib.classifiers.resnet import ResNet18
            return ResNet18(model_rng=model_rng,
                            num_classes=n_classes, in_channels=x_shape[0],
                            dropout=dropout,
                            add_head=add_head), \
                   n_classes if add_head else 512
        elif model_type == "mobilenet":
            return MobileNetV2Wrapper(model_rng=model_rng,
                                      num_classes=n_classes,
                                      dropout=dropout,
                                      add_head=add_head), \
                                    n_classes if add_head else 1024
        elif model_type == "resnet20":
            from alalib.classifiers.resnet import ResNet20
            return ResNet20(model_rng=model_rng,
                            num_classes=n_classes, in_channels=x_shape[0],
                            dropout=dropout,
                            add_head=add_head), \
                   n_classes if add_head else 512
        elif model_type == "mlp":
            return DenseModel(model_rng,
                              input_size=x_shape[-1],
                              num_classes=n_classes,
                              hidden_sizes=model_config["hidden"],
                              dropout=dropout,
                              add_head=add_head), \
                   n_classes if add_head else model_config["hidden"][-1]
        elif model_type == "bilstm":
            assert hasattr(dataset, "embedding_data_file"), "Dataset is missing the embedding file. This is specific to text datasets."
            embedding_data = torch.load(dataset.embedding_data_file)
            return BiLSTMModel(model_rng,
                               embedding_data=embedding_data,
                               num_classes=n_classes,
                               dropout=dropout), \
                   n_classes if add_head else model_config["hidden"][-1]
        else:
            raise NotImplementedError



def fit_and_evaluate(dataset:BaseDataset,
                     model_rng,
                     disable_progess_bar:bool=False,
                     max_epochs:int=4000,
                     patience:int=40):

    from alalib.core_base.helper_functions import EarlyStopping
    loss = nn.CrossEntropyLoss()
    model = dataset.get_classifier(model_rng)
    model = model.to(dataset.device)
    # optimizer = dataset.get_optimizer(model)
    if dataset.encoded:
        optim_cfg = dataset.config["optimizer_embedded"]
    else:
        optim_cfg = dataset.config["optimizer"]
    optimizer = dataset.get_optimizer(model)
    # optimizer = torch.optim.Adam(model.parameters(), lr=optim_cfg["lr"], weight_decay=optim_cfg["weight_decay"])

    train_dataloader = DataLoader(TensorDataset(dataset.x_train, dataset.y_train),
                                  batch_size=dataset.classifier_batch_size,
                                  shuffle=True)
    val_dataloader = DataLoader(TensorDataset(dataset.x_val, dataset.y_val), batch_size=512)
    test_dataloader = DataLoader(TensorDataset(dataset.x_test, dataset.y_test), batch_size=512)
    all_accs = []
    early_stop = EarlyStopping(patience=patience)
    iterator = tqdm(range(max_epochs), disable=disable_progess_bar, miniters=2)
    for e in iterator:
        model.train()
        for batch_x, batch_y in train_dataloader:
            yHat = model(batch_x)
            loss_value = loss(yHat, batch_y)
            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()

        # early stopping on validation
        model.eval()
        with torch.no_grad():
            loss_sum = 0.0
            for batch_x, batch_y in val_dataloader:
                yHat = model(batch_x)
                class_loss = loss(yHat, torch.argmax(batch_y.long(), dim=1))
                loss_sum += class_loss.detach().cpu().numpy()
            if early_stop.check_stop(loss_sum):
                print(f"Early stop after {e} epochs")
                break

        correct = 0.0
        test_loss = 0.0
        model.eval()
        for batch_x, batch_y in test_dataloader:
            yHat = model(batch_x)
            predicted = torch.argmax(yHat, dim=1)
            correct += (predicted == torch.argmax(batch_y, dim=1)).sum().item()
            class_loss = loss(yHat, torch.argmax(batch_y.long(), dim=1))
            test_loss += class_loss.detach().cpu().numpy()
        test_acc = correct / len(dataset.x_test)
        all_accs.append(test_acc)
        iterator.set_postfix({"test loss": "%1.4f"%test_loss, "test acc": "%1.4f"%test_acc})
    return all_accs


if __name__ == '__main__':
    import yaml
    import numpy as np
    from alalib.core_base.helper_functions import get_dataset_by_name
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = "splice"
    with open(f"configs/{dataset}.yaml", 'r') as f:
        config = yaml.load(f, yaml.Loader)
    DatasetClass = get_dataset_by_name(dataset)
    DatasetClass.inject_config(config)
    pool_rng = np.random.default_rng(1)
    dataset = DatasetClass("../datasets", config, pool_rng, encoded=0)
    dataset = dataset.to(device)
    model_rng = torch.Generator()
    model_rng.manual_seed(1)
    accs = fit_and_evaluate(dataset, model_rng)
    import matplotlib.pyplot as plt
    plt.plot(accs)

