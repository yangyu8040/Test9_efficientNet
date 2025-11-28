import os
import math
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets
from torchvision.models import EfficientNet_B0_Weights  # 只用它的 transforms
from model import efficientnet_b0


from utils import  train_one_epoch, evaluate


def main(args):
    # 设备设置
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(args)
    print('Start Tensorboard with "tensorboard --logdir=runs", view at http://localhost:6006/')
    tb_writer = SummaryWriter()
    os.makedirs("./weights", exist_ok=True)

    # ---- 预训练权重 与 官方 transforms（始终启用）----
    weights = EfficientNet_B0_Weights.DEFAULT
    train_tf = weights.transforms(antialias=True)
    val_tf = weights.transforms(antialias=True)





    # 实例化训练数据集
    train_dataset = datasets.ImageFolder(root=os.path.join(os.path.dirname(args.data_path), "train"), transform=train_tf)

    # 实例化验证数据集
    val_dataset = datasets.ImageFolder(root=os.path.join(os.path.dirname(args.data_path), "val"), transform=val_tf)

    batch_size = args.batch_size

    nw =0
    print(f"Using {nw} dataloader workers")


    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               pin_memory=True,
                                               num_workers=nw,
                                               persistent_workers=(nw > 0))  # <--- 加上这句

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             pin_memory=True,
                                             num_workers=nw,
                                             persistent_workers=(nw > 0))  # <--- 加上这句

    model = efficientnet_b0(num_classes=1000).to(device)

    # 本地预训练权重路径（你已经下载好的 efficientnetb0.pth）
    weights_path = r"D:\PythonProject\Test9_efficientNet\efficientnetb0.pth"
    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location="cpu")
        # strict=False：允许最后分类层对不上
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print("Missing keys:", missing)
        print("Unexpected keys:", unexpected)
    else:
        print(f"[warning] 预训练权重文件不存在: {weights_path}，将从头训练")

    # 替换分类头，适配你自己的类别数
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, args.num_classes).to(device)

    # ---- 可选：冻结除分类头外的层（只训练 classifier） ----
    if args.freeze_layers:
        for name, p in model.named_parameters():
            train_this = name.startswith("classifier.")
            p.requires_grad_(train_this)
            if train_this:
                print("training", name)
    # ---- 优化器 & 余弦退火 ----
    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(pg, lr=args.lr, momentum=0.9, weight_decay=1E-4)
    lf = lambda x: ((1 + math.cos(x * math.pi / args.epochs)) / 2) * (1 - args.lrf) + args.lrf
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    scaler = torch.amp.GradScaler('cuda')
    total_start = time.time()
    for epoch in range(args.epochs):
        epoch_idx = epoch + 1
        epoch_start = time.time()
        mean_loss = train_one_epoch(model=model,
                                    optimizer=optimizer,
                                    data_loader=train_loader,
                                    device=device,
                                    epoch=epoch,
                                    scaler=scaler)

        scheduler.step()

        # validate
        acc = evaluate(model=model, data_loader=val_loader, device=device)
        print(f"[epoch {epoch_idx}] accuracy: {round(acc, 3)}")

        tb_writer.add_scalar("loss", mean_loss, epoch)
        tb_writer.add_scalar("accuracy", acc, epoch)
        tb_writer.add_scalar("learning_rate", optimizer.param_groups[0]['lr'], epoch)

        torch.save(model.state_dict(), f"./weights/model-{epoch}.pth")
        epoch_time = time.time() - epoch_start
        print(f"[epoch {epoch_idx}] accuracy: {round(acc, 3)}, time: {epoch_time:.1f}s")
    total_time = time.time() - total_start
    hours, rem = divmod(total_time, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"Training finished. Total time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_classes', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--lrf', type=float, default=0.01)
    parser.add_argument("--data-path", type=str, default=r"D:\PythonProject\data_set\flower_data\flower_photos")
    parser.add_argument("--freeze-layers", action="store_true", help="freeze all layers except classifier")
    parser.add_argument("--device", default="cuda:0", help='e.g. "cuda:0" or "cpu"')
    opt = parser.parse_args()

    main(opt)
