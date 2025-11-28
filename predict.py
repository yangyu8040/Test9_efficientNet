import os
import json
import argparse

import torch
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import matplotlib.pyplot as plt




def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ---- torchvision 官方预训练权重，用其自带的 transforms，确保与训练一致 ----
    weights = EfficientNet_B0_Weights.DEFAULT
    infer_tf = weights.transforms(antialias=True)  # Resize / CenterCrop / Normalize

    # ---- 读取图片 ----

    assert os.path.exists(args.image), f"file: '{args.image}' does not exist."
    img = Image.open(args.image).convert("RGB")
    plt.imshow(img)
    img_tensor = infer_tf(img)  # [C, H, W]
    img_tensor = img_tensor.unsqueeze(0)  # [1, C, H, W]

    # ---- 读取类别索引映射 ----
    assert os.path.exists(args.class_idx), f"file: '{args.class_idx}' does not exist."
    with open(args.class_idx, "r", encoding="utf-8") as f:
        class_indict = json.load(f)

    # ---- 构建模型（结构需与训练时一致），并加载你训练好的权重 ----
    model = efficientnet_b0(weights=weights).to(device)  # 先载入预训练，结构对齐
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, args.num_classes).to(device)


    assert os.path.exists(args.weights), f"file: '{args.weights}' does not exist."
    state = torch.load(args.weights, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[load_state_dict] missing={missing}, unexpected={unexpected}")


    model.eval()
    with torch.no_grad():
        logits = model(img_tensor.to(device)).squeeze(0).cpu()  # [num_classes]
        prob = torch.softmax(logits, dim=0)
        pred_idx = int(torch.argmax(prob))
        pred_prob = prob[pred_idx].item()

    # ---- 打印与显示结果（仅 Top-1）----
    print_res = f"class: {class_indict[str(pred_idx)]}   prob: {pred_prob:.3f}"
    print(print_res)
    plt.title(print_res)
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default="../tulip.jpg", help="path to input image")
    parser.add_argument("--class-idx", dest="class_idx", type=str, default="./class_indices.json",
                        help="class index json path")
    parser.add_argument("--weights", type=str, default="./weights/model-29.pth",
                        help="trained weights (state_dict)")
    parser.add_argument("--num-classes", dest="num_classes", type=int, default=5)
    args = parser.parse_args()
    main(args)
