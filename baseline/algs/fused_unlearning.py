import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
SAVE_MODEL_DIR = os.path.join(BASE_DIR, 'save_model')
os.makedirs(os.path.join(RESULTS_DIR, 'client'), exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'class'), exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, 'sample'), exist_ok=True)
os.makedirs(SAVE_MODEL_DIR, exist_ok=True)

import time
import math
import pandas as pd
import torch
from tqdm import tqdm

from models.Model_base import *
from models import LeNet_FashionMNIST, CNN_Cifar10, CNN_Cifar100
from utils import init_network, test_class_forget, test_client_forget
from dataset.data_utils import *
from algs.fl_base import Base
import torch.optim as optim
import copy
import logging
import matplotlib.pyplot as plt
from utils import *
import random
from models.Model_base import *
from torch.utils.data import DataLoader, TensorDataset


# ─────────────────────────────────────────────────────────────────────────────
# Helper: resolve batch size regardless of which attr name run_night1 uses.
# main.py registers --local_batch_size; run_night1.py may use 'local_bs',
# 'local_batch_size', or 'batch'. We try all three and fall back to 64.
# ─────────────────────────────────────────────────────────────────────────────
def _get_batch_size(args) -> int:
    for attr in ('local_bs', 'local_batch_size', 'batch', 'batch_size'):
        v = getattr(args, attr, None)
        if v is not None:
            return int(v)
    return 64


def apply_sparsity_mask(model, sparsity: float) -> None:
    for name, param in model.named_parameters():
        if ("lora_A" in name or "lora_B" in name) and param.requires_grad:
            with torch.no_grad():
                flat = param.data.abs().flatten()
                k = max(1, int(flat.numel() * sparsity))
                threshold = flat.kthvalue(flat.numel() - k + 1).values
                mask = param.data.abs() >= threshold
                param.data.mul_(mask.float())


def sanitize_loaders(loaders, batch_size: int, min_samples: int = 2):
    """Return a new list of DataLoaders guaranteed to never yield batch_size=1."""
    safe = []
    for loader in loaders:
        if loader is None:
            continue
        try:
            dataset = loader.dataset
            if hasattr(dataset, 'tensors'):
                imgs, lbls = dataset.tensors
            else:
                imgs_list, lbls_list = [], []
                for x, y in loader:
                    imgs_list.append(x)
                    lbls_list.append(y)
                if not imgs_list:
                    continue
                imgs = torch.cat(imgs_list)
                lbls = torch.cat(lbls_list)
        except Exception:
            safe.append(loader)
            continue

        n = len(imgs)
        if n < min_samples:
            continue

        if n < 2:
            imgs = imgs.repeat(2, *([1] * (imgs.dim() - 1)))[:2]
            lbls = lbls.repeat(2)[:2]
            n = 2

        new_ds = TensorDataset(imgs, lbls)
        new_loader = DataLoader(
            new_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=(n > batch_size),
        )
        safe.append(new_loader)
    return safe


class FUSED(Base):
    def __init__(self, args):
        super(FUSED, self).__init__(args)
        self.args = args
        self.log_dir = f"logs/fused_{self.args.data_name}_{self.args.alpha}"
        self.param_change_dict = {}
        self.param_size = {}

    def train_normal(self, global_model, client_all_loaders, test_loaders):
        checkpoints_ls = []
        result_list = []
        param_list = []
        for name, param in global_model.named_parameters():
            self.param_change_dict[name] = 0
            self.param_size[name] = 0

        for epoch in tqdm(range(self.args.global_epoch), desc="[Normal Training] Global Epochs"):
            selected_clients = list(np.random.choice(range(self.args.num_user), size=int(self.args.num_user*self.args.fraction), replace=False))
            select_client_loaders = [client_all_loaders[idx] for idx in selected_clients]
            client_models = self.global_train_once(epoch, global_model, select_client_loaders, test_loaders, self.args, checkpoints_ls)

            global_model = self.fedavg(client_models)

            if self.args.forget_paradigm == 'sample':
                avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(self, epoch, global_model, self.args, test_loaders)
                tqdm.write('Epoch={}, jingdu={}, acc_zero={}, avg_test_acc={}'.format(epoch, avg_jingdu, avg_acc_zero, avg_test_acc))
                result_list.extend(test_result_ls)
            elif self.args.forget_paradigm == 'client':
                avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, epoch, global_model, self.args, test_loaders)
                tqdm.write('Epoch={}, avg_f_acc={}, avg_r_acc={}'.format(epoch, avg_f_acc, avg_r_acc))
                result_list.extend(test_result_ls)
            elif self.args.forget_paradigm == 'class':
                avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(self, epoch, global_model, self.args, test_loaders)
                tqdm.write('Epoch={}, avg_f_acc={}, avg_r_acc={}'.format(epoch, avg_f_acc, avg_r_acc))
                result_list.extend(test_result_ls)

            if self.args.paradigm == 'fused':
                diff_ls = list(self.param_change_dict.values())
                name_list = list(self.param_change_dict.keys())
                diff_ls_ = [float(i) for i in diff_ls]
                param_list.append(diff_ls_)

        if self.args.paradigm == 'fused' and param_list:
            df_params = pd.DataFrame(param_list, columns=name_list)
            df_params.to_csv(os.path.join(RESULTS_DIR, 'param_change_{}_distri_{}.csv'.format(self.args.data_name, self.args.alpha)))

        torch.save(global_model.state_dict(), os.path.join(SAVE_MODEL_DIR, 'global_model_{}.pth'.format(self.args.data_name)))

        if self.args.forget_paradigm == 'sample':
            df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Jingdu', 'Acc_zero', 'Test_acc'])
        elif self.args.forget_paradigm == 'client':
            df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Class_id', 'Label_num', 'Test_acc', 'Test_loss'])
        elif self.args.forget_paradigm == 'class':
            df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Class_id', 'Test_acc', 'Test_loss'])
        if self.args.save_normal_result:
            df.to_csv(os.path.join(RESULTS_DIR, 'Acc_loss_fl_{}_data_{}_distri_{}.csv'.format(self.args.forget_paradigm, self.args.data_name, self.args.alpha)))

        return global_model, client_models

    def forget_client_train(self, global_model, client_all_loaders, test_loaders):
        global_model.load_state_dict(torch.load(os.path.join(SAVE_MODEL_DIR, 'global_model_{}.pth'.format(self.args.data_name))))
        avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, 1, global_model, self.args, test_loaders)
        tqdm.write('FUSED-epoch-{}-client forget, Avg_r_acc: {}, Avg_f_acc: {}'.format('xxxx', avg_r_acc, avg_f_acc))

        fused_model = Lora(self.args, global_model)
        torch.save(fused_model.state_dict(), os.path.join(SAVE_MODEL_DIR, 'global_fusedmodel_{}.pth'.format(self.args.data_name)))

        checkpoints_ls = []
        result_list = []
        consume_time = 0
        # FIX: resolve batch size safely regardless of Namespace attr name
        bs = _get_batch_size(self.args)

        for epoch in tqdm(range(self.args.global_epoch), desc="[Client Unlearning] Global Epochs"):
            fused_model.train()
            selected_clients = [i for i in range(self.args.num_user) if i not in self.args.forget_client_idx]
            raw_loaders = select_part_sample(self.args, client_all_loaders, selected_clients)

            # FIX: sanitize to prevent batch_size=1 BatchNorm crash
            select_client_loaders = sanitize_loaders(raw_loaders, batch_size=bs)

            std_time = time.time()
            client_models = self.global_train_once(epoch, fused_model, select_client_loaders, test_loaders, self.args, checkpoints_ls)
            end_time = time.time()
            avg_model = self.fedavg(client_models)
            consume_time += end_time - std_time
            fused_model.load_state_dict(avg_model.state_dict())
            fused_model.eval()

            avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, epoch, fused_model, self.args, test_loaders)
            result_list.extend(test_result_ls)
            tqdm.write('FUSED-epoch-{}-client forget, Avg_r_acc: {:.4f}, Avg_f_acc: {:.4f}'.format(epoch, avg_r_acc, avg_f_acc))

        df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Class_id', 'Label_num', 'Test_acc', 'Test_loss'])
        df['Comsume_time'] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv(os.path.join(RESULTS_DIR, '{}/Acc_loss_fused_{}_data_{}_distri_{}_fnum_{}.csv'.format(
                    self.args.forget_paradigm, self.args.forget_paradigm, self.args.data_name,
                    self.args.alpha, len(self.args.forget_class_idx))))
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv(os.path.join(RESULTS_DIR, '{}/Acc_loss_fused_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv'.format(
                    self.args.forget_paradigm, self.args.forget_paradigm, self.args.data_name,
                    self.args.alpha, len(self.args.forget_class_idx), self.args.cut_sample)))

        apply_sparsity_mask(fused_model, getattr(self.args, 'sparsity', 0.10))
        return fused_model

    def forget_class(self, global_model, client_all_loaders, test_loaders):
        checkpoints_ls = []
        result_list = []
        consume_time = 0
        # FIX: resolve batch size safely
        bs = _get_batch_size(self.args)

        filtered_loaders = erase_forget_class(self.args, copy.deepcopy(client_all_loaders))

        # FIX: sanitize filtered loaders upfront, re-map by client index
        safe_loader_map = {}
        for idx, ld in enumerate(filtered_loaders):
            imgs, lbls = [], []
            for batch in ld:
                imgs.append(batch[0]); lbls.append(batch[1])
            if not imgs:
                continue                        # skip empty clients entirely
            all_imgs = torch.cat(imgs)
            all_lbls = torch.cat(lbls)
            if len(all_imgs) < 2:
                continue                        # too small for BN
            from torch.utils.data import TensorDataset, DataLoader
            safe_loader_map[idx] = DataLoader(
                TensorDataset(all_imgs, all_lbls),
                batch_size=self.args.local_batch_size,
                shuffle=True,
                drop_last=True               # ← this is what kills the BN crash
            )
        # Rebuild as list so indexing still works (missing clients just stay absent)
        # selected_clients below will only pick from valid indices
        filtered_loaders = [safe_loader_map.get(i) for i in range(self.args.num_user)]

        fused_model = Lora(self.args, global_model)
        for epoch in range(self.args.global_epoch):
            fused_model.train()
            selected_clients = list(np.random.choice(
                range(self.args.num_user),
                size=int(self.args.num_user * self.args.fraction),
                replace=False
            ))

            select_client_loaders = [
                safe_loader_map[idx]
                for idx in selected_clients
                if idx in safe_loader_map
            ]

            if not select_client_loaders:
                tqdm.write(f'Epoch={epoch}: no clients with remaining data after filtering, skipping round.')
                continue

            std_time = time.time()
            client_models = self.global_train_once(
                epoch, fused_model, select_client_loaders, test_loaders,
                self.args, checkpoints_ls
            )
            end_time = time.time()
            avg_model = self.fedavg(client_models)
            fused_model.load_state_dict(avg_model.state_dict(), strict=False)
            consume_time += end_time - std_time

            avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(
                self, epoch, fused_model, self.args, test_loaders
            )
            result_list.extend(test_result_ls)
            print('Epoch={}, Remember Test Acc={:.4f}, Forget Test Acc={:.4f}'.format(
                epoch, avg_r_acc, avg_f_acc
            ))

        df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Class_id', 'Test_acc', 'Test_loss'])
        df['Comsume_time'] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv('./results/{}/Acc_loss_fused_{}_data_{}_distri_{}_fnum_{}.csv'.format(
                    self.args.forget_paradigm, self.args.forget_paradigm,
                    self.args.data_name, self.args.alpha,
                    len(self.args.forget_class_idx)))
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv('./results/{}/Acc_loss_fused_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv'.format(
                    self.args.forget_paradigm, self.args.forget_paradigm,
                    self.args.data_name, self.args.alpha,
                    len(self.args.forget_class_idx), self.args.cut_sample))

        apply_sparsity_mask(fused_model, getattr(self.args, 'sparsity', 0.10))
        return fused_model

    def forget_sample(self, global_model, client_all_loaders, test_loaders):
        checkpoints_ls = []
        result_list = []
        consume_time = 0

        fused_model = Lora(self.args, global_model)
        for epoch in tqdm(range(self.args.global_epoch), desc="[Sample Unlearning] Global Epochs"):
            fused_model.train()
            selected_clients = list(np.random.choice(range(self.args.num_user), size=int(self.args.num_user * self.args.fraction), replace=False))

            self.select_forget_idx = list()
            select_client_loaders = list()
            record = -1
            for idx in selected_clients:
                select_client_loaders.append(client_all_loaders[idx])
                record += 1
                if idx in self.args.forget_client_idx:
                    self.select_forget_idx.append(record)

            std_time = time.time()
            client_models = self.global_train_once(epoch, fused_model, select_client_loaders, test_loaders, self.args, checkpoints_ls)
            end_time = time.time()
            fused_model = self.fedavg(client_models)
            consume_time += end_time - std_time

            avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(self, epoch, fused_model, self.args, test_loaders)
            result_list.extend(test_result_ls)
            tqdm.write('Epoch={}, jingdu={}, acc_zero={}, avg_test_acc={}'.format(epoch, avg_jingdu, avg_acc_zero, avg_test_acc))

        df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Jingdu', 'Acc_zero', 'Test_acc'])
        df['Comsume_time'] = consume_time

        if self.args.cut_sample == 1.0:
            if self.args.save_normal_result:
                df.to_csv(os.path.join(RESULTS_DIR, '{}/Acc_loss_fused_{}_data_{}_distri_{}_fnum_{}.csv'.format(
                    self.args.forget_paradigm, self.args.forget_paradigm, self.args.data_name,
                    self.args.alpha, len(self.args.forget_class_idx))))
        elif self.args.cut_sample < 1.0:
            if self.args.save_normal_result:
                df.to_csv(os.path.join(RESULTS_DIR, '{}/Acc_loss_fused_{}_data_{}_distri_{}_fnum_{}_partdata_{}.csv'.format(
                    self.args.forget_paradigm, self.args.forget_paradigm, self.args.data_name,
                    self.args.alpha, len(self.args.forget_class_idx), self.args.cut_sample)))

        return fused_model

    def relearn_unlearning_knowledge(self, unlearning_model, client_all_loaders, test_loaders):
        checkpoints_ls = []
        all_global_models = list()
        all_client_models = list()
        global_model = unlearning_model
        result_list = []

        all_global_models.append(global_model)
        std_time = time.time()
        for epoch in tqdm(range(self.args.global_epoch), desc="[Relearn] Global Epochs"):
            if self.args.forget_paradigm == 'client':
                select_client_loaders = [client_all_loaders[idx] for idx in self.args.forget_client_idx]
            elif self.args.forget_paradigm == 'class':
                client_loaders = select_forget_class(self.args, copy.deepcopy(client_all_loaders))
                select_client_loaders = [v for v in client_loaders if v is not None]
            elif self.args.forget_paradigm == 'sample':
                client_loaders = select_forget_sample(self.args, copy.deepcopy(client_all_loaders))
                select_client_loaders = [v for v in client_loaders if v is not None]

            client_models = self.global_train_once(epoch, global_model, select_client_loaders, test_loaders, self.args, checkpoints_ls)
            all_client_models += client_models
            global_model = self.fedavg(client_models)
            all_global_models.append(copy.deepcopy(global_model).to('cpu'))
            end_time = time.time()
            consume_time = end_time - std_time

            if self.args.forget_paradigm == 'client':
                avg_f_acc, avg_r_acc, test_result_ls = test_client_forget(self, epoch, global_model, self.args, test_loaders)
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Class_id', 'Label_num', 'Test_acc', 'Test_loss', 'Comsume_time'])
            elif self.args.forget_paradigm == 'class':
                avg_f_acc, avg_r_acc, test_result_ls = test_class_forget(self, epoch, global_model, self.args, test_loaders)
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Class_id', 'Test_acc', 'Test_loss', 'Comsume_time'])
            elif self.args.forget_paradigm == 'sample':
                avg_jingdu, avg_acc_zero, avg_test_acc, test_result_ls = test_backdoor_forget(self, epoch, global_model, self.args, test_loaders)
                for item in test_result_ls:
                    item.append(consume_time)
                result_list.extend(test_result_ls)
                df = pd.DataFrame(result_list, columns=['Epoch', 'Client_id', 'Jingdu', 'Acc_zero', 'Test_acc', 'Comsume_time'])

            global_model.to('cpu')
            tqdm.write("Relearn Round = {}".format(epoch))

        if self.args.cut_sample == 1.0:
            df.to_csv(os.path.join(RESULTS_DIR, '{}/relearn_data_{}_distri_{}_fnum_{}_algo_{}.csv'.format(
                self.args.forget_paradigm, self.args.data_name, self.args.alpha,
                len(self.args.forget_class_idx), self.args.paradigm)), index=False)
        elif self.args.cut_sample < 1.0:
            df.to_csv(os.path.join(RESULTS_DIR, '{}/relearn_data_{}_distri_{}_fnum_{}_algo_{}_partdata_{}.csv'.format(
                self.args.forget_paradigm, self.args.data_name, self.args.alpha,
                len(self.args.forget_class_idx), self.args.paradigm, self.args.cut_sample)), index=False)
        return