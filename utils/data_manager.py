import logging
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from utils.data import iCIFAR10, iCIFAR100, iImageNet100, iImageNet1000,iAMD,iDrebin,iVirusshare,iVirusshareYear
from tqdm import tqdm
from collections import Counter
import random 
import csv
import hashlib
import json
import os
from pathlib import Path
from utils.inputs import image_path
class DataManager(object):
    def __init__(self, dataset_name, shuffle, seed, init_cls, increment,
                 order_mode=None, args=None):
        self.dataset_name = dataset_name
        self.init_cls = init_cls
        self.args = args or {}
        self.sample_metadata = {}
        self.excluded_training_groups = set()
        self.kshot_support = {}
        # [FIX-2] keep the seed so that per-class subsampling is reproducible
        self.seed = seed
        self._setup_data(dataset_name, shuffle, seed, order_mode)
        if init_cls <= 0 or increment <= 0:
            raise ValueError('init_cls and increment must be positive')
        assert init_cls <= len(self._class_order), "No enough classes."  
        self._increments = [init_cls]
        while sum(self._increments) + increment < len(self._class_order):
            self._increments.append(increment)
        offset = len(self._class_order) - sum(self._increments)
        if offset > 0:
            self._increments.append(offset)

    @property
    def nb_tasks(self):
        return len(self._increments)

    def get_task_size(self, task):
        return self._increments[task]
    
    def get_accumulate_tasksize(self,task):
        return sum(self._increments[:task+1])
    
    def get_total_classnum(self):
        return len(self._class_order)

    def get_dataset(
        self, indices, source, mode, appendent=None, ret_data=False, m_rate=None,
        max_per_class=None,
    ):
        """Return a DummyDataset.

        [FIX-2] ``max_per_class`` caps the number of *new-class* samples used
        per class (the replay/exemplar part passed via ``appendent`` is left
        untouched).  It implements the sample-size sweep K in {1,2,5,10,20,50}
        used to delimit the scarce-sample / few-shot boundary (RQ on limits).
        """
        if source == "train":
            x, y = self._train_data, self._train_targets
        elif source == "test":
            x, y = self._test_data, self._test_targets
        else:
            raise ValueError("Unknown data source {}.".format(source))

        if mode == "train":
            trsf = transforms.Compose([*self._train_trsf, *self._common_trsf])
        elif mode == "flip":
            trsf = transforms.Compose(
                [
                    *self._test_trsf,
                    transforms.RandomHorizontalFlip(p=1.0),
                    *self._common_trsf,
                ]
            )
        elif mode == "test":
            trsf = transforms.Compose([*self._test_trsf, *self._common_trsf])
        else:
            raise ValueError("Unknown mode {}.".format(mode))

        data, targets = [], []
        for idx in indices:
            if m_rate is None:
                class_data, class_targets = self._select(
                    x, y, low_range=idx, high_range=idx + 1
                )
            else:
                class_data, class_targets = self._select_rmm(
                    x, y, low_range=idx, high_range=idx + 1, m_rate=m_rate
                )
            # [FIX-2] deterministic per-class cap (K-shot sweep)
            if source == 'train' and max_per_class is not None and idx >= self.init_cls and len(class_data) > int(max_per_class):
                k = int(max_per_class)
                rng = np.random.RandomState(int(self.seed) + int(idx))
                pick = rng.choice(len(class_data), k, replace=False)
                class_data, class_targets = class_data[pick], class_targets[pick]
            data.append(class_data)
            targets.append(class_targets)

        if appendent is not None and len(appendent) != 0:
            appendent_data, appendent_targets = appendent
            data.append(appendent_data)
            targets.append(appendent_targets)

        data = np.concatenate(data) if data else np.array([], dtype=str)
        targets = np.concatenate(targets).astype(np.int64) if targets else np.array([], dtype=np.int64)
        if source == 'train':
            self._assert_training_access(data, targets)

        if ret_data:
            return data, targets, DummyDataset(data, targets, trsf, self.use_path)
        else:
            return DummyDataset(data, targets, trsf, self.use_path)

        
    def get_finetune_dataset(self,known_classes,total_classes,source,mode,appendent,type="ratio"):
        if self.sample_metadata:
            raise RuntimeError('Legacy finetune sampler is disabled; use the audited manifest training pool')
        if source == 'train':
            x, y = self._train_data, self._train_targets
        elif source == 'test':
            x, y = self._test_data, self._test_targets
        else:
            raise ValueError('Unknown data source {}.'.format(source))

        if mode == 'train':
            trsf = transforms.Compose([*self._train_trsf, *self._common_trsf])
        elif mode == 'test':
            trsf = transforms.Compose([*self._test_trsf, *self._common_trsf])
        else:
            raise ValueError('Unknown mode {}.'.format(mode))
        val_data = []
        val_targets = []

        old_num_tot = 0
        appendent_data, appendent_targets = appendent

        for idx in range(0, known_classes):
            append_data, append_targets = self._select(appendent_data, appendent_targets,
                                                       low_range=idx, high_range=idx+1)
            num=len(append_data)
            if num == 0:
                continue
            old_num_tot += num
            val_data.append(append_data)
            val_targets.append(append_targets)
        if type == "ratio":
            new_num_tot = int(old_num_tot*(total_classes-known_classes)/known_classes)
        elif type == "same":
            new_num_tot = old_num_tot
        else:
            assert 0, "not implemented yet"
        new_num_average = int(new_num_tot/(total_classes-known_classes))
        for idx in range(known_classes,total_classes):
            class_data, class_targets = self._select(x, y, low_range=idx, high_range=idx+1)
            val_indx = np.random.choice(len(class_data),new_num_average, replace=False)
            val_data.append(class_data[val_indx])
            val_targets.append(class_targets[val_indx])
        val_data=np.concatenate(val_data)
        val_targets = np.concatenate(val_targets)
        return DummyDataset(val_data, val_targets, trsf, self.use_path)

    def get_dataset_with_split(
        self, indices, source, mode, appendent=None, val_samples_per_class=0
    ):
        if self.sample_metadata:
            raise RuntimeError('Legacy random validation split is disabled; BiC uses permanent group holdouts')
        if source == "train":
            x, y = self._train_data, self._train_targets
        elif source == "test":
            x, y = self._test_data, self._test_targets
        else:
            raise ValueError("Unknown data source {}.".format(source))

        if mode == "train":
            trsf = transforms.Compose([*self._train_trsf, *self._common_trsf])
        elif mode == "test":
            trsf = transforms.Compose([*self._test_trsf, *self._common_trsf])
        else:
            raise ValueError("Unknown mode {}.".format(mode))

        train_data, train_targets = [], []
        val_data, val_targets = [], []
        for idx in indices:
            class_data, class_targets = self._select(
                x, y, low_range=idx, high_range=idx + 1
            )
            val_indx = np.random.choice(
                len(class_data), val_samples_per_class, replace=False
            )
            train_indx = list(set(np.arange(len(class_data))) - set(val_indx))
            val_data.append(class_data[val_indx])
            val_targets.append(class_targets[val_indx])
            train_data.append(class_data[train_indx])
            train_targets.append(class_targets[train_indx])

        if appendent is not None:
            appendent_data, appendent_targets = appendent
            for idx in range(0, int(np.max(appendent_targets)) + 1):
                append_data, append_targets = self._select(
                    appendent_data, appendent_targets, low_range=idx, high_range=idx + 1
                )
                val_indx = np.random.choice(
                    len(append_data), val_samples_per_class, replace=False
                )
                train_indx = list(set(np.arange(len(append_data))) - set(val_indx))
                val_data.append(append_data[val_indx])
                val_targets.append(append_targets[val_indx])
                train_data.append(append_data[train_indx])
                train_targets.append(append_targets[train_indx])

        train_data, train_targets = np.concatenate(train_data), np.concatenate(
            train_targets
        )
        val_data, val_targets = np.concatenate(val_data), np.concatenate(val_targets)

        return DummyDataset(
            train_data, train_targets, trsf, self.use_path
        ), DummyDataset(val_data, val_targets, trsf, self.use_path)

    def _setup_data(self, dataset_name, shuffle, seed, order_mode=None):
        if self.args.get('manifest'):
            self._setup_manifest(dataset_name, seed)
            return
        if dataset_name.lower() in ('iamd', 'ivirusshare', 'ivirusshareyear'):
            raise ValueError('The release requires an explicit audited manifest and frozen class_order_file')
        idata = _get_idata(dataset_name)
        idata.download_data()

        # Data
        self._train_data, self._train_targets = idata.train_data, idata.train_targets
        self._test_data, self._test_targets = idata.test_data, idata.test_targets
        self.use_path = idata.use_path

        # Transforms
        self._train_trsf = idata.train_trsf
        self._test_trsf = idata.test_trsf
        self._common_trsf = idata.common_trsf

        # Order
        order = None
        if shuffle:
            order = [i for i in range(len(np.unique(self._train_targets)))]
            np.random.seed(seed)
            order = np.random.permutation(len(order)).tolist()
        else:
            # ------------------------------------------------------------------
            # [FIX-8] 两类排序都被保留下来，并按数据集选择。
            #
            # 论文的 AMD / VirusShareImg 实验实际使用的是 "count" 分支（base =
            # 样本数最多的 init_cls 个家族），而 VirusShareYearsImg 使用
            # "temporal" 分支（类别索引即年份顺序，base = 前 40 个）。
            # 发布版代码里 "count" 分支被整段注释掉，只剩 "temporal"，直接用
            # 它重跑会让 base 家族变成字母序前 60/25 个，结果与论文不可比。
            # 已用历史日志逐项核对：两种分支都能复现当时打印的 base_order。
            # ------------------------------------------------------------------
            class_counts = Counter(self._train_targets)
            print("the class_counts is ", class_counts)
            cls_num_list = [count for _, count in sorted(class_counts.items())]
            print("the cls_num_list is ", cls_num_list)
            n_cls = len(np.unique(self._train_targets))

            order_mode = order_mode or getattr(idata, "order_mode", "count")
            if order_mode == "temporal":
                order = list(range(n_cls))
                print("the init order is:", order)
                base_order = order[: self.init_cls]
                incremental_order = order[self.init_cls:]
            elif order_mode == "count":
                sorted_indices = sorted(
                    range(len(cls_num_list)), key=lambda k: cls_num_list[k], reverse=True
                )
                print("the sorted_indices is", sorted_indices)
                base_order = sorted_indices[: self.init_cls]
                incremental_order = sorted_indices[self.init_cls:]
            elif order_mode == "random":
                order = list(range(n_cls))
                rng = random.Random(seed)
                rng.shuffle(order)
                base_order = order[: self.init_cls]
                incremental_order = order[self.init_cls:]
            else:
                raise ValueError("Unknown class_order_mode {}.".format(order_mode))

            print("the base_order is", base_order)
            random.seed(seed)
            random.shuffle(incremental_order)
            print("the incremental_order is", incremental_order)
            order = base_order + incremental_order

        self._class_order = order
        logging.info(self._class_order)

        # Map indices
        self._train_targets = _map_new_class_index(
            self._train_targets, self._class_order
        )
        self._test_targets = _map_new_class_index(self._test_targets, self._class_order)

    def _setup_manifest(self, dataset_name, seed):
        root = Path(self.args.get('data_root') or os.environ.get('KINDROID_DATA_ROOT') or
                    os.environ.get('KD_DATA_ROOT') or '../data').expanduser()
        if not root.is_absolute():
            root = Path(__file__).resolve().parents[1] / root
        root = root.resolve()
        self.data_root = root
        manifest = Path(self.args['manifest'])
        if not manifest.is_absolute(): manifest = root / manifest
        order_file = Path(self.args['class_order_file'])
        if not order_file.is_absolute(): order_file = root / order_file
        self.manifest_path, self.order_path = manifest, order_file
        with manifest.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f, delimiter='\t'))
        order_obj = json.loads(order_file.read_text(encoding='utf-8-sig'))
        names = order_obj['class_order'] if isinstance(order_obj, dict) else order_obj
        if len(names) != len(set(names)) or set(names) != {r['family'] for r in rows}:
            raise ValueError('Frozen class order does not match manifest families')
        if not rows or {r['split'] for r in rows} - {'train','test'}:
            raise ValueError('Active manifest must contain train/test only')
        self.class_names = list(names)
        alphabetical = sorted(names)
        self._class_order = [alphabetical.index(n) for n in names]
        mapping = {n:i for i,n in enumerate(names)}
        self.use_path = True
        self._train_trsf = [transforms.Grayscale(1), transforms.RandomHorizontalFlip(), transforms.Resize((256,256))]
        self._test_trsf = [transforms.Grayscale(1), transforms.Resize((256,256))]
        norm = {'iamd':(0.199,0.178), 'ivirusshare':(0.2474,0.1804), 'ivirusshareyear':(0.2499,0.1823)}[dataset_name.lower()]
        self._common_trsf = [transforms.ToTensor(), transforms.Normalize([norm[0]],[norm[1]])]
        group_splits = {}
        data = {'train':[], 'test':[]};targets = {'train':[], 'test':[]}
        for row in rows:
            path = image_path(root, row['path']).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('Missing or escaping manifest image: '+str(path))
            if str(path) in self.sample_metadata:
                raise ValueError('Duplicate path in active manifest')
            group = row['group_id']
            if group in group_splits and group_splits[group] != row['split']:
                raise ValueError('Content group spans train and test')
            group_splits[group] = row['split']
            self.sample_metadata[str(path)] = dict(row)
            data[row['split']].append(str(path));targets[row['split']].append(mapping[row['family']])
        self._train_data = np.array(data['train'])
        self._test_data = np.array(data['test'])
        self._train_targets = np.array(targets['train'], dtype=np.int64)
        self._test_targets = np.array(targets['test'], dtype=np.int64)
        # Same ranked groups across K: K=1 is a strict subset of K=5 for each seed.
        cap = self.args.get('max_train_per_class')
        if cap is not None:
            cap = int(cap)
            if cap <= 0: raise ValueError('K must be positive')
            kept = []
            for label, family in enumerate(names):
                indices = np.flatnonzero(self._train_targets == label).tolist()
                if label < self.init_cls:
                    kept.extend(indices);continue
                groups = {}
                for i in indices:
                    group = self.sample_metadata[str(self._train_data[i])]['group_id']
                    groups.setdefault(group,[]).append(i)
                ranked = sorted(groups, key=lambda g:hashlib.sha256(f'{seed}/{family}/{g}'.encode()).hexdigest())
                selected = [min(groups[g], key=lambda i:self.sample_metadata[str(self._train_data[i])]['sample_id']) for g in ranked[:cap]]
                kept.extend(selected)
                self.kshot_support[family] = {'requested':cap,'actual':len(selected),'available_groups':len(groups),
                                             'sample_ids':[self.sample_metadata[str(self._train_data[i])]['sample_id'] for i in selected]}
            self._train_data = self._train_data[kept];self._train_targets = self._train_targets[kept]
        self._allowed_training_paths = dict(zip(map(str,self._train_data),map(int,self._train_targets)))
        self._initial_allowed_training_paths = dict(self._allowed_training_paths)
        logging.info('Frozen order: %s', names)
        logging.info('Manifest %s; train=%d test=%d', manifest, len(self._train_data),len(self._test_data))

    def exclude_training_groups(self, group_ids):
        self.excluded_training_groups.update(group_ids)
        keep = np.array([self.sample_metadata[str(p)]['group_id'] not in self.excluded_training_groups for p in self._train_data], dtype=bool)
        self._train_data = self._train_data[keep]
        self._train_targets = self._train_targets[keep]
        self._allowed_training_paths = dict(zip(map(str,self._train_data),map(int,self._train_targets)))

    def _assert_training_access(self, data, targets):
        if not self.sample_metadata:
            return
        for path, target in zip(data, targets):
            expected = self._allowed_training_paths.get(str(path))
            if expected is None or expected != int(target):
                raise ValueError('Sample or label outside allowed training budget: '+str(path))

    def make_dataset(self, data, targets, mode='test', role='validation'):
        if mode not in ('train','test'):
            raise ValueError('Unknown mode '+str(mode))
        if mode == 'train':
            self._assert_training_access(data, targets)
        elif role == 'validation' and self.sample_metadata:
            for path,target in zip(data,targets):
                if (self._initial_allowed_training_paths.get(str(path)) != int(target) or
                    self.sample_metadata[str(path)]['group_id'] not in self.excluded_training_groups):
                    raise ValueError('Validation must use a reserved group from the allowed training budget')
        ts = self._train_trsf if mode=='train' else self._test_trsf
        ds = DummyDataset(np.asarray(data), np.asarray(targets,dtype=np.int64),
                          transforms.Compose([*ts,*self._common_trsf]), self.use_path)
        ds.role = role
        return ds

    def _select(self, x, y, low_range, high_range):
        idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
        
        if isinstance(x,np.ndarray):
            x_return = x[idxes]
        else:
            x_return = []
            for id in idxes:
                x_return.append(x[id])
        return x_return, y[idxes]

    def _select_rmm(self, x, y, low_range, high_range, m_rate):
        assert m_rate is not None
        if m_rate != 0:
            idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
            selected_idxes = np.random.randint(
                0, len(idxes), size=int((1 - m_rate) * len(idxes))
            )
            new_idxes = idxes[selected_idxes]
            new_idxes = np.sort(new_idxes)
        else:
            new_idxes = np.where(np.logical_and(y >= low_range, y < high_range))[0]
        return x[new_idxes], y[new_idxes]

    def getlen(self, index):
        # [FIX-11] 原实现 np.sum(np.where(y == index)) 返回的是"满足条件的
        # 下标之和"，不是样本数。FOSTER 用它构造 cls_num_list 并据此计算
        # 类平衡权重，结果权重几乎退化为均匀，等于削弱了基线。
        y = self._train_targets
        return int(np.sum(y == index))


class DummyDataset(Dataset):
    def __init__(self, images, labels, trsf, use_path=False):
        
        assert len(images) == len(labels), "Data size error!"
        self.images = images
        self.labels = labels
        self.trsf = trsf
        self.use_path = use_path

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if self.use_path:
            image = self.trsf(pil_loader(self.images[idx]))
        else:
            image = self.trsf(Image.fromarray(self.images[idx]))
        label = self.labels[idx]

        return idx, image, label


def _map_new_class_index(y, order):
    return np.array(list(map(lambda x: order.index(x), y)))

"""
map(func,list) 会将list中的每一个元素传入func中进行处理，返回一个新的list
lambda x: order.index(x) 会返回order中x的索引
map(lambda x: order.index(x), y) 会返回一个新的list，list中的每一个元素是y中的元素在order中的索引
这里返回的是真实标签序列（self._train_targets）在增量学习类序列（self._class_order）中的索引

"""


def _get_idata(dataset_name):
    name = dataset_name.lower()
    if name == "cifar10":
        return iCIFAR10()
    elif name == "cifar100":
        return iCIFAR100()
    elif name == "imagenet1000":
        return iImageNet1000()
    elif name == "imagenet100":
        return iImageNet100()
    elif name == "iamd":
        return iAMD()
    elif name == "idrebin":
        return iDrebin()
    elif name =="ivirusshare":
        return iVirusshare()
    elif name =="ivirusshareyear":
        return iVirusshareYear()
    else:
        raise NotImplementedError("Unknown dataset {}.".format(dataset_name))


def pil_loader(path):
    """
    Ref:
    https://pytorch.org/docs/stable/_modules/torchvision/datasets/folder.html#ImageFolder
    """
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


def accimage_loader(path):
    """
    Ref:
    https://pytorch.org/docs/stable/_modules/torchvision/datasets/folder.html#ImageFolder
    accimage is an accelerated Image loader and preprocessor leveraging Intel IPP.
    accimage is available on conda-forge.
    """
    import accimage

    try:
        return accimage.Image(path)
    except IOError:
        # Potentially a decoding problem, fall back to PIL.Image
        return pil_loader(path)


def default_loader(path):
    """
    Ref:
    https://pytorch.org/docs/stable/_modules/torchvision/datasets/folder.html#ImageFolder
    """
    from torchvision import get_image_backend

    if get_image_backend() == "accimage":
        return accimage_loader(path)
    else:
        return pil_loader(path)
