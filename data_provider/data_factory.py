from data_provider.data_loader import PTBXLloader, CPSC2018loader, CODE2loader, CSN, Echonext
from torch.utils.data import DataLoader

data_dict = {
    'PTB-XL': PTBXLloader,
    'CPSC2018': CPSC2018loader,
    'CODE-2': CODE2loader,
    'CSN': CSN,
    "Echonext": Echonext
}


def data_provider(args, flag):
    Data = data_dict[args.data]

    shuffle_flag = str(flag).upper() in ('TRAIN', 'TRAIN_FEW_SHOT')   # ← 只有训练集打乱
    batch_size = args.batch_size

    if args.task_name == 'classification' or args.task_name == 'few_shot_classification':
        drop_last = False
        data_set = Data(args=args, root_path=args.root_path, flag=flag)
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
        )
        return data_set, data_loader


        return data_set, data_loader
