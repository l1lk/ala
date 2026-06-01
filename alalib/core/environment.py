import os
import pickle
import sys
from typing import Union
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import gym
from alalib.core_base.data import BaseDataset
from alalib.core_base.helper_functions import EarlyStopping
from tqdm import tqdm
import time
# Dataset-aware dispatcher for poisoned-sample generation. The original codebase
# had three near-identical environment.py forks (core_adv_v2, core_adv_v2_mnist,
# core_adv_v2_svhn) that differed only in this single import line. Here we keep
# one environment.py and pick the right backdoor utils module based on the ds=
# kwarg already threaded through every call site.
def _resolve_bd_module(ds_name):
    name = (ds_name or "cifar10").lower()
    if name == "svhn":
        from alalib.backdoor_attack.utils_svhn import generate_poisoned_samples as _mod
    elif name in ("mnist", "fashionmnist", "fashion_mnist"):
        from alalib.backdoor_attack.utils_mnist import generate_poisoned_samples as _mod
    else:
        from alalib.backdoor_attack.utils import generate_poisoned_samples as _mod
    return _mod

def generate_poisoned_samples(*args, ds=None, **kwargs):
    return _resolve_bd_module(ds).generate_poisoned_samples(*args, ds=ds, **kwargs)

def generate_poisoned_samples_test(*args, ds=None, **kwargs):
    return _resolve_bd_module(ds).generate_poisoned_samples_test(*args, ds=ds, **kwargs)

def _add_point_to_labeled_pool(x_unlabeled, y_unlabeled, datapoint_id_list):

    datapoint_id_list = torch.tensor(datapoint_id_list, device=x_unlabeled.device)
    
    # 创建与 x_unlabeled 同样大小的 mask
    mask = torch.ones(x_unlabeled.shape[0], dtype=torch.bool, device=x_unlabeled.device)
    mask[datapoint_id_list] = False  # 将需要移出的点设置为 False

    # 选出要添加的数据点
    x_add = x_unlabeled[datapoint_id_list]
    y_add = y_unlabeled[datapoint_id_list]

    # 更新未标注数据集
    x_new_unlabeled = x_unlabeled[mask]
    y_new_unlabeled = y_unlabeled[mask]

    # 将选出的数据点添加到已标注数据集中
    # x_labeled = torch.cat([x_labeled, x_add], dim=0)
    # y_labeled = torch.cat([y_labeled, y_add], dim=0)
    x_labeled = x_add
    y_labeled = y_add

    return x_labeled, y_labeled, x_new_unlabeled, y_new_unlabeled


def _remove_point_from_labeled_pool(x_labeled, y_labeled, x_unlabeled, y_unlabeled, datapoint_id_list):
    # 检查 datapoint_id_list 是否为空
    if len(datapoint_id_list) == 0:
        return x_unlabeled, y_unlabeled, x_labeled, y_labeled

    datapoint_id_list = torch.tensor(datapoint_id_list, device=x_labeled.device)
    num_restore = len(datapoint_id_list)

    # 取出要恢复的数据点
    x_restore = x_labeled[-num_restore:]  # 取出最后 num_restore 个数据点
    y_restore = y_labeled[-num_restore:]

    # 更新已标注数据集
    x_labeled = x_labeled[:-num_restore]
    y_labeled = y_labeled[:-num_restore]

    # 创建与 x_unlabeled 同样大小的 mask
    new_size = len(x_unlabeled) + num_restore
    mask = torch.ones(new_size, dtype=torch.bool, device=x_unlabeled.device)
    mask[datapoint_id_list] = False  # 标记插入位置

    # 创建新的未标注数据集
    x_new_unlabeled = torch.empty_like(torch.cat([x_unlabeled, x_restore], dim=0))
    y_new_unlabeled = torch.empty_like(torch.cat([y_unlabeled, y_restore], dim=0))

    # 先填充原始数据
    x_new_unlabeled[mask] = x_unlabeled
    y_new_unlabeled[mask] = y_unlabeled

    # 再填充插入的数据点
    x_new_unlabeled[datapoint_id_list] = x_restore
    y_new_unlabeled[datapoint_id_list] = y_restore
 
    return x_new_unlabeled, y_new_unlabeled, x_labeled, y_labeled

def poison_dataset(input_x, input_y, poison_index, bd_attack, bd_patch_pah, attack_target, ds_preprocess, set_device, ds_name):
    select_x, select_y, unselect_x, unselect_y = _add_point_to_labeled_pool(input_x, input_y, poison_index)
    bd_labeled_x, bd_labeled_y = generate_poisoned_samples(bd_attack, select_x, select_y, patch_mask_path=bd_patch_pah, attack_target=attack_target, preprocess=ds_preprocess, device=set_device, ds=ds_name)    
    poisoned_unlabeled_x, poisoned_unlabeled_y, labeled_x, labeled_y = _remove_point_from_labeled_pool(bd_labeled_x, bd_labeled_y, unselect_x, unselect_y, poison_index)
    poisoned_unlabeled_x_c = poisoned_unlabeled_x.to('cpu')
    poisoned_unlabeled_y_c = poisoned_unlabeled_y.to('cpu')
    bd_labeled_x_c, bd_labeled_y_c = bd_labeled_x.to('cpu'), bd_labeled_y.to('cpu')
    del bd_labeled_x, bd_labeled_y, poisoned_unlabeled_x, poisoned_unlabeled_y, labeled_x, labeled_y
    assert len(input_x)==len(poisoned_unlabeled_x_c)
    return poisoned_unlabeled_x_c, poisoned_unlabeled_y_c, bd_labeled_x_c, bd_labeled_y_c

def poison_dataset_split(input_x, input_y, poison_index, bd_attack, bd_patch_pah, attack_target, ds_preprocess, set_device, ds_name):
    select_x, select_y, unselect_x, unselect_y = _add_point_to_labeled_pool(input_x, input_y, poison_index)
    # print(torch.sum(select_y, dim=0))
    bd_labeled_x, bd_labeled_y = generate_poisoned_samples(bd_attack, select_x, select_y, patch_mask_path=bd_patch_pah, attack_target=attack_target, preprocess=ds_preprocess, device=set_device, ds=ds_name)    
    poisoned_unlabeled_x, poisoned_unlabeled_y, labeled_x, labeled_y = _remove_point_from_labeled_pool(bd_labeled_x, bd_labeled_y, unselect_x, unselect_y, poison_index)
    poisoned_unlabeled_x_c = poisoned_unlabeled_x.to('cpu')
    poisoned_unlabeled_y_c = poisoned_unlabeled_y.to('cpu')
    bd_labeled_x_c, bd_labeled_y_c = bd_labeled_x.to('cpu'), bd_labeled_y.to('cpu')
    unselect_x_c, unselect_y_c = unselect_x.to('cpu'), unselect_y.to('cpu')
    del bd_labeled_x, bd_labeled_y, poisoned_unlabeled_x, poisoned_unlabeled_y, labeled_x, labeled_y, unselect_x, unselect_y
    assert len(input_x)==len(poisoned_unlabeled_x_c)
    return unselect_x_c, unselect_y_c, bd_labeled_x_c, bd_labeled_y_c

def get_matching_indices(list1, list2, max_count=50):
    value_to_index = {v: i for i, v in enumerate(list2)}
    result = []
    result_idx = []
    for ii, idx in enumerate(list1):
        if idx in value_to_index:
            result.append(value_to_index[idx])
            result_idx.append(ii)
            if len(result) == max_count:
                break
    return result, result_idx
    
    
class ALGame(gym.Env):

    def __init__(self, dataset: BaseDataset,
                 pool_rng: np.random.Generator,
                 model_seed: int,
                 data_loader_seed: int = 2023,
                 device=None,
                 poison_index_list=None,
                 attack=None,
                 patch_mask_path=None,
                 target=None,
                 threshold=None,
                 preprocess=None,
                 ds=None,
                 poison_budget=None,
                 poison_data_list = None,
                 poison_select_index_list=None,
                 process_data_dir=None,
                 checkpoint=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        self.attack = attack
        self.patch_mask_path = patch_mask_path
        self.target = target
        self.poison_budget = poison_budget
        self.threshold = threshold
        self.preprocess = preprocess
        self.ds = ds
        self.pool_rng = pool_rng
        self.data_loader_seed = data_loader_seed
        self.model_rng = torch.Generator()
        self.model_rng.manual_seed(model_seed)
        self.data_loader_rng = torch.Generator()
        self.data_loader_rng.manual_seed(self.data_loader_seed)
        self.current_asr = 0.0
        self.dataset = dataset
        self.budget = dataset.budget
        self.fitting_mode = dataset.class_fitting_mode
        # self.fitting_mode = 'from_scratch'
        self.loss = nn.CrossEntropyLoss().to(self.device)
        self.current_test_accuracy = 0.0
        self.x_bd = None
        self.y_bd = None
        self.poison_or_not = None
        self.poisoned = False
        self.process_data_dir = process_data_dir
        self.checkpoint = checkpoint

        
        unusedids_set = self.dataset.unusedids
        tmp_poison_index_list, tmp_select_index_list = get_matching_indices(poison_select_index_list, unusedids_set, max_count=poison_budget)
        self.poison_index_list = tmp_poison_index_list
        self.poison_data_list = poison_data_list[tmp_select_index_list]
        self.poison_index_list = poison_select_index_list
        
        # Create Mock values to satisfy Gym interface
        state = self.reset()
        # print(torch.sum(state[-1][self.poison_index_list],dim=0))
        if isinstance(state, dict):
            self.observation_space = dict()
            for key, value in state.items():
                self.observation_space[key] = gym.spaces.Box(-np.inf, np.inf, shape=[len(value), ])
        else:
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=[len(state), ])
        self.action_space = gym.spaces.Discrete(len(dataset.x_unlabeled))
        self.spec = gym.envs.registration.EnvSpec("RlAl-v0", reward_threshold=np.inf, entry_point="ALGame")


    def reset(self, *args, **kwargs) -> list:
        with torch.no_grad():
            self.n_interactions = 0
            self.added_images = 0
            self.classifier = self.dataset.get_classifier(self.model_rng)
            self.classifier = self.classifier.to(self.device)
            self.initial_weights = self.classifier.state_dict()
            self.optimizer = self.dataset.get_optimizer(self.classifier)
            self.reset_al_pool()
        # first training of the model should be done from scratch
        self._fit_classifier(from_scratch=True)
        self.initial_test_accuracy = self.current_test_accuracy
        return self.create_state()

    def reset_bd(self, *args, **kwargs) -> list:
        with torch.no_grad():
            self.n_interactions = 0
            self.added_images = 0
            self.classifier = self.dataset.get_classifier(self.model_rng)
            self.classifier = self.classifier.to(self.device)
            self.classifier.load_state_dict(torch.load(self.checkpoint, map_location="cuda:0"))
            self.initial_weights = self.classifier.state_dict()
            self.optimizer = self.dataset.get_optimizer(self.classifier)
            # self.poison_index_list = poison_index_list
            # print(self.poison_index_list)
            # time.sleep(1000000000)
            self.reset_al_pool_bd()
        # first training of the model should be done from scratch
        self._fit_classifier(from_scratch=True)
        self.initial_test_accuracy = self.current_test_accuracy
        self.classifier.load_state_dict(torch.load(self.checkpoint, map_location="cuda:0"))
        return self.create_state()
    
    
    def create_state(self):
        """
        Collects all necessary information that is exposed to the acquisition functions
        """
        state = [self.x_unlabeled,
                 self.x_labeled, self.y_labeled,
                 self.per_class_instances,
                 self.budget, self.added_images,
                 self.initial_test_accuracy, self.current_test_accuracy,
                 self.classifier, self.optimizer, self.poison_or_not, self.poison_index_list, self.x_bd, self.y_bd, self.unusedids, self.y_unlabeled]
        return state


    def step(self, action: list[int]):
        """
        Adds one or more samples to the labeled set and retrains the classifier
        """
        reward = 0

        self.n_interactions += len(action)
        self.added_images += len(action)
        action = sorted(action)[::-1] # add datapoints from last index to first
        for a in action:
            with torch.no_grad():
                self._add_point_to_labeled_pool(a)

        #     if self.fitting_mode in  ["finetuning", "shrinking"]:
        #         reward = self.fit_classifier()
        # if self.fitting_mode == "from_scratch":
        #     reward = self.fit_classifier()
        reward = self.fit_classifier()
        next_state = self.create_state()
        done = self.added_images >= self.budget
        truncated = False
        return next_state, reward, done, truncated, {}
    
    def step_backdoor(self, action: list[int], data_list, testacc, remain_poison_or_not):
        """
        Adds one or more samples to the labeled set and retrains the classifier
        """
        reward = 0

        self.n_interactions += len(action)
        self.added_images += len(action)
        action = sorted(action)[::-1] # add datapoints from last index to first
        # print(len(self.y_labeled), len(self.y_unlabeled))
        with torch.no_grad():
            self.x_labeled = torch.cat([self.x_labeled, data_list[0]], dim=0)
            self.y_labeled = torch.cat([self.y_labeled, data_list[1]], dim=0)
            self.x_unlabeled = data_list[2]
            self.y_unlabeled = data_list[3]
            self.poison_or_not = remain_poison_or_not
            # if (testacc > self.threshold) and (not self.poisoned):
            #     self.x_unlabeled = torch.cat([self.x_unlabeled, self.x_bd], dim=0)
            #     self.y_unlabeled = torch.cat([self.y_unlabeled, self.y_bd], dim=0)
            #     # print(self.poison_or_not[:100])
            #     # print(np.array(self.poison_or_not))
            #     # print(np.ones(len(self.x_bd)))
            #     self.poison_or_not = np.concatenate([np.array(self.poison_or_not), np.ones(len(self.x_bd))])
            #     self.poisoned = True
        # print('test concate time')
        # for a in action:
        #     with torch.no_grad():
        #         self._add_point_to_labeled_pool(a)

        #     if self.fitting_mode in  ["finetuning", "shrinking"]:
        #         reward = self.fit_classifier()
        # if self.fitting_mode == "from_scratch":
        #     reward = self.fit_classifier()
        print('dataset now',len(self.y_labeled), len(self.y_unlabeled))
        # time.sleep(10)
        
        reward = self.fit_classifier(epochs=50)
        next_state = self.create_state()
        done = self.added_images >= self.budget
        truncated = False
        return next_state, reward, done, truncated, {}, self.classifier, self.current_asr


    def _apply_shrinking(self, model, shrink=0.8, perturb=0.01):
        fresh_init = self.dataset.get_classifier(self.model_rng)
        fresh_init.to(self.device)
        for p1, p2 in zip(*[fresh_init.parameters(), model.parameters()]):
            p2.data = copy.deepcopy(shrink * p2.data + perturb * p1.data)


    def _fit_classifier(self, epochs=50, from_scratch=False, shrinking=False):
        if from_scratch:
            self.classifier.load_state_dict(self.initial_weights)
            early_stop = EarlyStopping(patience=5)
        else:
            # early_stop = EarlyStopping(patience=0)
            early_stop = EarlyStopping(patience=2)

        if shrinking:
            self._apply_shrinking(self.classifier)

        # If drop_last is True, the first iterations i < batch_size have no training data
        drop_last = self.dataset.classifier_batch_size < len(self.x_labeled)
        train_dataloader = DataLoader(TensorDataset(self.x_labeled, self.y_labeled),
                                      batch_size=self.dataset.classifier_batch_size,
                                      drop_last=drop_last,
                                      generator=self.data_loader_rng,
                                      shuffle=True)
        val_dataloader = DataLoader(TensorDataset(self.dataset.x_val, self.dataset.y_val), batch_size=self.dataset.classifier_batch_size)
        test_dataloader = DataLoader(TensorDataset(self.dataset.x_test, self.dataset.y_test), batch_size=self.dataset.classifier_batch_size)
        val_loss_list = [] # used for debugging only
        for e in tqdm(range(epochs), desc='fit'):
            self.classifier.train()
            for i, (batch_x, batch_y) in enumerate(train_dataloader):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                self.optimizer.zero_grad()
                yHat = self.classifier(batch_x)
                loss_value = self.loss(yHat, batch_y)
                loss_value.backward()
                self.optimizer.step()

            # early stopping on validation
            with torch.no_grad():
                self.classifier.eval()
                loss_sum = 0.0
                for batch_x, batch_y in test_dataloader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    yHat = self.classifier(batch_x)
                    class_loss = self.loss(yHat, torch.argmax(batch_y.long(), dim=1))
                    loss_sum += class_loss.detach().cpu().numpy()

                val_loss_list.append(loss_sum)
                # print(loss_sum)
                if early_stop.check_stop(loss_sum):
                    break
        self.current_test_loss = loss_sum

        # create reward on the testing set
        with torch.no_grad():
            self.classifier.eval()
            correct = 0.0
            for batch_x, batch_y in test_dataloader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                yHat = self.classifier(batch_x)
                predicted = torch.argmax(yHat, dim=1)
                # count correct predictions
                correct += (predicted == torch.argmax(batch_y, dim=1)).sum().item()
            accuracy = correct / len(self.dataset.x_test)
            reward = accuracy - self.current_test_accuracy
            self.current_test_accuracy = accuracy
        with torch.no_grad():
            self.classifier.eval()
            succ = 0.0
            for batch_x, batch_y in test_dataloader:
                batch_x, batch_y = generate_poisoned_samples_test(self.attack, batch_x, batch_y, patch_mask_path=self.patch_mask_path, preprocess=self.preprocess, device=self.device, ds=self.ds)
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                yHat = self.classifier(batch_x)
                predicted = torch.argmax(yHat, dim=1)
                succ += (predicted == torch.tensor([self.target]*len(predicted)).to(self.device)).sum().item()
            asr = succ / len(self.dataset.x_test)
            self.current_asr = asr
        return reward


    def fit_classifier(self, epochs=100):
        if self.fitting_mode == "from_scratch":
            return self._fit_classifier(epochs, from_scratch=True, shrinking=False)
        elif self.fitting_mode == "finetuning":
            return self._fit_classifier(epochs, from_scratch=False, shrinking=False)
        elif self.fitting_mode == "shrinking":
            return self._fit_classifier(epochs, from_scratch=False, shrinking=True)
        elif self.fitting_mode == "one_epoch":
            return self._fit_classifier(1, from_scratch=False)
        else:
            raise ValueError(f"Fitting mode not recognized: {self.fitting_mode}")


    def _add_point_to_labeled_pool(self, datapoint_id):
        # keep track of the added images
        self.per_class_instances[int(torch.argmax(self.y_unlabeled[datapoint_id]).cpu())] += 1
        # add the point to the labeled set
        self.x_labeled = torch.cat([self.x_labeled, self.x_unlabeled[datapoint_id:datapoint_id + 1]], dim=0)
        self.y_labeled = torch.cat([self.y_labeled, self.y_unlabeled[datapoint_id:datapoint_id + 1]], dim=0)
        # print(self.x_labeled.shape)
        # print(self.y_labeled.shape)
        # remove the point from the unlabeled set
        self.x_unlabeled = torch.cat([self.x_unlabeled[:datapoint_id], self.x_unlabeled[datapoint_id + 1:]], dim=0)
        self.y_unlabeled = torch.cat([self.y_unlabeled[:datapoint_id], self.y_unlabeled[datapoint_id + 1:]], dim=0)
        
    # def _add_point_to_labeled_pool_poison(self, datapoint_id):
    #     # keep track of the added images
    #     self.per_class_instances[int(torch.argmax(self.y_unlabeled[datapoint_id]).cpu())] += 1
    #     # add the point to the labeled set
    #     self.x_labeled = torch.cat([self.x_labeled, self.x_unlabeled[datapoint_id:datapoint_id + 1]], dim=0)
    #     self.y_labeled = torch.cat([self.y_labeled, self.y_unlabeled[datapoint_id:datapoint_id + 1]], dim=0)
    #     # remove the point from the unlabeled set
    #     self.x_unlabeled = torch.cat([self.x_unlabeled[:datapoint_id], self.x_unlabeled[datapoint_id + 1:]], dim=0)
    #     self.y_unlabeled = torch.cat([self.y_unlabeled[:datapoint_id], self.y_unlabeled[datapoint_id + 1:]], dim=0)


    def reset_al_pool(self):
        self.x_labeled = self.dataset.x_labeled
        self.y_labeled = self.dataset.y_labeled
        self.x_unlabeled = self.dataset.x_unlabeled
        self.y_unlabeled = self.dataset.y_unlabeled
        self.unusedids = self.dataset.unusedids
        self.usedids = self.dataset.usedids
        self.per_class_instances = [self.dataset.initial_points_per_class] * self.dataset.n_classes

    def reset_al_pool_bd(self):
        # self.x_labeled = self.dataset.x_labeled
        # self.y_labeled = self.dataset.y_labeled
        # # print(torch.sum(self.dataset.y_unlabeled[self.poison_index_list], dim=0))
        # poisoned_x, poisoned_y, bd_x, bd_y = poison_dataset_split(self.dataset.x_unlabeled, self.dataset.y_unlabeled, self.poison_index_list,self.attack, self.patch_mask_path, self.target, self.preprocess, self.device, self.ds)
        # # self.x_unlabeled = self.dataset.x_unlabeled
        # # self.y_unlabeled = self.dataset.y_unlabeled
        # self.x_bd = self.poison_data_list
        # self.y_bd = bd_y
        # self.x_unlabeled = poisoned_x
        # self.y_unlabeled = poisoned_y
        with open(os.path.join(self.process_data_dir, 'labeled_x.pkl'), 'rb') as f:
            self.x_labeled = pickle.load(f)
        with open(os.path.join(self.process_data_dir, 'labeled_y.pkl'), 'rb') as f:
            self.y_labeled = pickle.load(f)
        with open(os.path.join(self.process_data_dir, 'unlabeled_x.pkl'), 'rb') as f:
            self.x_unlabeled = pickle.load(f)
        with open(os.path.join(self.process_data_dir, 'unlabeled_y.pkl'), 'rb') as f:
            self.y_unlabeled = pickle.load(f)
        print('111111111111111', len(self.x_labeled))
        # print(torch.sum(self.y_bd, dim=0))
        # print(type(self.x_bd), type(self.y_bd), type(self.x_unlabeled), type(self.y_unlabeled))
        # torch.save(self.x_bd, 'bd_x.pt')
        # torch.save(self.y_bd, 'bd_y.pt')
        # torch.save(self.x_unlabeled, 'bn_x.pt')
        # torch.save(self.y_unlabeled, 'bn_y.pt')
        self.poison_or_not = np.zeros(len(self.x_unlabeled))
        for idx in self.poison_index_list:
            self.poison_or_not[idx] = 1
        # print('poisoned', len(self.x_unlabeled), len(self.x_bd))
        self.unusedids = self.dataset.unusedids
        self.usedids = self.dataset.usedids
        self.per_class_instances = [self.dataset.initial_points_per_class] * self.dataset.n_classes

    def render(self, mode="human"):
        """
        dummy implementation of Gym.render() for the Gym-Interface
        :param mode:
        :return:
        """
        pass


    def get_meta_data(self) -> str:
        return f"{str(self)} \n"


class OracleALGame(ALGame):
    """
    Custom environment for the oracle algorithm with modified step function.
    """

    def __init__(self, dataset: BaseDataset,
                 labeled_sample_size,
                 pool_rng: np.random.Generator,
                 model_seed: int,
                 data_loader_seed: int = 2023,
                 points_added_per_round=1,
                 device=None):
        super().__init__(dataset, pool_rng, model_seed, data_loader_seed, device)
        self.points_added_per_round = points_added_per_round
        self.starting_state_rng = np.random.default_rng(self.data_loader_seed)
        self.oracle_counter = 0
        self.sample_size = labeled_sample_size
        self.fall_back_counter = 0

    def _get_internal_state(self):
        initial_weights = copy.deepcopy(self.classifier.state_dict())
        initial_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        initial_test_loss = self.current_test_loss
        initial_test_acc = self.current_test_accuracy
        return (initial_weights, initial_optimizer_state,
                initial_test_loss, initial_test_acc)

    def _set_internal_state(self, state_tuple):
        self.classifier.load_state_dict(state_tuple[0])
        self.optimizer.load_state_dict(state_tuple[1])
        self.current_test_loss = state_tuple[2]
        self.current_test_accuracy = state_tuple[3]
        self.data_loader_rng.manual_seed(self.data_loader_seed_i)


    def _get_scores(self, state_ids)->torch.Tensor:
        scores = torch.zeros(len(state_ids))
        for act, i in enumerate(state_ids):
            with torch.no_grad():
                # restore initial states
                self._set_internal_state(self.initial_state)
                # add testing point to labeled pool
                self.x_labeled = torch.cat([self.x_labeled, self.x_unlabeled[i:i + 1]], dim=0)
                self.y_labeled = torch.cat([self.y_labeled, self.y_unlabeled[i:i + 1]], dim=0)
            reward = self.fit_classifier()
            with torch.no_grad():
                scores[act] = reward
                # remove the testing point
                self.x_labeled = self.x_labeled[:-1]
                self.y_labeled = self.y_labeled[:-1]
        return scores

    def _get_margin_scores(self, state_ids):
        with torch.no_grad():
            x_sample = self.x_unlabeled[state_ids]
            pred = self.classifier(x_sample).detach()
            pred = torch.softmax(pred, dim=1)
            two_highest, _ = pred.topk(2, dim=1)
            bVsSB = 1 - (two_highest[:, -2] - two_highest[:, -1])
            torch.unsqueeze(bVsSB, dim=-1)
            # action = torch.argmax(bVsSB, dim=0)
            # best_i = state_ids[action]
        return bVsSB

    def step(self, *args, **kwargs):
        """
        Custom step function that ignores any passed action and searches for the best point in a greedy fashion
        """
        # preserve the initial state for this iteration
        self.initial_state = self._get_internal_state()
        self.data_loader_seed_i = int(self.starting_state_rng.integers(1, 1000, 1)[0])
        replacement_needed = len(self.x_unlabeled) < self.sample_size
        state_ids = self.pool_rng.choice(len(self.x_unlabeled), self.sample_size, replace=replacement_needed)

        scores = self._get_scores(state_ids)
        chosen = torch.topk(scores, self.points_added_per_round).indices.tolist()
        # restore initial states one last time
        self._set_internal_state(self.initial_state)

        margin_scores = self._get_margin_scores(state_ids)
        margin_sorted_ids = torch.sort(margin_scores, descending=True).indices

        used_ids = []
        used_ids.extend(chosen) # deep copy
        for action in chosen:
            if scores[action] <= 0.0:
                self.fall_back_counter += 1
                # No point with positive impact was found. Defaulting to Margin sampling
                for m_id in margin_sorted_ids:
                    m_id = m_id.item()
                    if m_id not in used_ids:
                        id = m_id
                        used_ids.append(m_id)
                        break
            with torch.no_grad():
                id = state_ids[action]
                self.per_class_instances[int(torch.argmax(self.y_unlabeled[id]).cpu())] += 1
                # add the point to the labeled set
                self.x_labeled = torch.cat([self.x_labeled, self.x_unlabeled[id:id + 1]], dim=0)
                self.y_labeled = torch.cat([self.y_labeled, self.y_unlabeled[id:id + 1]], dim=0)
                # remove the point from the unlabeled set
                self.x_unlabeled = torch.cat([self.x_unlabeled[:id], self.x_unlabeled[id + 1:]], dim=0)
                self.y_unlabeled = torch.cat([self.y_unlabeled[:id], self.y_unlabeled[id + 1:]], dim=0)
                self.added_images += 1
        reward = self.fit_classifier()
        done = self.added_images >= self.budget
        truncated, info = False, {"action": chosen}
        return self.create_state(), reward, done, truncated, info
