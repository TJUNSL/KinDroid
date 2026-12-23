import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None
    # [FIX-8] 任务划分方式：
    #   "count"    —— base = 样本数最多的 init_cls 个家族（AMD / VirusShareImg
    #                 当年实际使用的协议，已用日志核对）
    #   "temporal" —— 类别索引即时间顺序，base = 前 init_cls 个（YearsImg）
    #   "random"   —— 随机划分，用于顺序鲁棒性对照
    order_mode = "count"


class iCIFAR10(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=63 / 255),
        transforms.ToTensor(),
    ]
    test_trsf = [transforms.ToTensor()]
    common_trsf = [
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010)
        ),
    ]

    class_order = np.arange(10).tolist()

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR10("./data", train=True, download=True)
        test_dataset = datasets.cifar.CIFAR10("./data", train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iCIFAR100(iData):
    use_path = False
    train_trsf = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
        transforms.ToTensor()
    ]
    test_trsf = [transforms.ToTensor()]
    common_trsf = [
        transforms.Normalize(
            mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761)
        ),
    ]

    class_order = np.arange(100).tolist()

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100("./data", train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100("./data", train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iImageNet1000(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    class_order = np.arange(1000).tolist()

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "[DATA-PATH]/train/"
        test_dir = "[DATA-PATH]/val/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class iImageNet100(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    class_order = np.arange(1000).tolist()

    def download_data(self):
        assert 0, "You should specify the folder of your dataset"
        train_dir = "[DATA-PATH]/train/"
        test_dir = "[DATA-PATH]/val/"

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

class iAMD(iData):
    use_path = True

    train_trsf = [transforms.Grayscale(1),transforms.RandomHorizontalFlip(),
        transforms.Resize((256,256)),

    ]
    test_trsf = [transforms.Grayscale(1),
        transforms.Resize((256,256)),

    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.199], std=[0.178]),
    ]

    class_order = np.arange(35).tolist()

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        train_dir = r'AMD/train'
        # [FIX-1] was r'AMD/train': AMD was evaluated on the training split,
        # which invalidated every AMD number reported in the paper.
        test_dir = r'AMD/test'
        assert train_dir.rstrip('/\\') != test_dir.rstrip('/\\'), (
            "train_dir and test_dir are identical ({}); refusing to evaluate "
            "on the training split".format(train_dir)
        )

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        # print('the train_targets is:',self.train_targets)
        # print('the train_data is:',self.train_data)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
        
        
        """
        self.train_data, self.test_data 分别返回的是一个列表，列表中的每个元素图片的路径
        self.train_targets, self.test_targets 分别返回的是一个列表，列表中的每个元素是图片的标签
        
        """


class iDrebin(iData):
    use_path = True

    train_trsf = [transforms.Grayscale(1),transforms.RandomHorizontalFlip(),
                  transforms.Resize((256, 256)),

                  ]
    test_trsf = [transforms.Grayscale(1),
                 transforms.Resize((256, 256)),

                 ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.2019], std=[0.1803]),
    ]


    class_order = np.arange(20).tolist()

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        train_dir = r'Drebin/train'
        test_dir = r'Drebin/test'

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        # print('the train_targets is:',self.train_targets)
        # print('the train_data is:',self.train_data)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

        """
        self.train_data, self.test_data 分别返回的是一个列表，列表中的每个元素图片的路径
        self.train_targets, self.test_targets 分别返回的是一个列表，列表中的每个元素是图片的标签

        """

class iVirusshare(iData):
    use_path = True

    train_trsf = [transforms.Grayscale(1) ,transforms.RandomHorizontalFlip(),
                  transforms.Resize((256, 256)),

                  ]
    test_trsf = [transforms.Grayscale(1),
                 transforms.Resize((256, 256)),

                 ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.2474], std=[0.1804]),
    ]

    class_order = np.arange(120).tolist()

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        train_dir = r'Virusshare/train'
        test_dir = r'Virusshare/test'

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        # print('the train_targets is:',self.train_targets)
        # print('the train_data is:',self.train_data)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

        """
        self.train_data, self.test_data 分别返回的是一个列表，列表中的每个元素图片的路径
        self.train_targets, self.test_targets 分别返回的是一个列表，列表中的每个元素是图片的标签

        """
        
        
        
        
       
class iVirusshareYear(iData):
    use_path = True
    order_mode = "temporal"   # [FIX-8] 前 40 个家族为 2014-2018，后 10 个为 2019

    train_trsf = [transforms.Grayscale(1),transforms.RandomHorizontalFlip(),
                  transforms.Resize((256, 256))

                  ]
    test_trsf = [transforms.Grayscale(1),
                 transforms.Resize((256, 256)),

                 ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.2499], std=[0.1823]),
    ]

    class_order = np.arange(50).tolist()

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        train_dir = r'virusshareyear/train'
        test_dir = r'virusshareyear/test'

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        # print('the train_targets is:',self.train_targets)
        # print('the train_data is:',self.train_data)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

        """
        self.train_data, self.test_data 分别返回的是一个列表，列表中的每个元素图片的路径
        self.train_targets, self.test_targets 分别返回的是一个列表，列表中的每个元素是图片的标签

        """
