import argparse
import os
import time
from collections import OrderedDict

import torch
from PIL import Image
import torchvision.transforms as transforms
import numpy as np   # <<--- THÊM NÈ

import tools
from model import VggEncoder


def load_checkpoint_clean(path, device):
    """
    Load checkpoint và tự động loại bỏ prefix 'module.' nếu có.
    Hỗ trợ cả dạng state_dict và dạng {'state_dict': ...}
    """
    ckpt = torch.load(path, map_location=device)

    # Trường hợp checkpoint dạng {"state_dict": ...}
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    new_state = OrderedDict()
    for k, v in state_dict.items():
        # Bỏ prefix "module."
        if k.startswith("module."):
            new_k = k[7:]
        else:
            new_k = k
        new_state[new_k] = v
    return new_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="./result")
    parser.add_argument("--no_crop", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # ---- CHỌN THIẾT BỊ ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---- LOAD ẢNH ----
    imgA_path = os.path.join(args.image_path, "front.jpg")
    imgB_path = os.path.join(args.image_path, "left.jpg")
    imgC_path = os.path.join(args.image_path, "right.jpg")

    if not (os.path.exists(imgA_path) and os.path.exists(imgB_path) and os.path.exists(imgC_path)):
        raise FileNotFoundError("Thiếu front.jpg, left.jpg hoặc right.jpg trong folder ảnh!")

    imgA = Image.open(imgA_path).convert("RGB")
    imgB = Image.open(imgB_path).convert("RGB")
    imgC = Image.open(imgC_path).convert("RGB")

    # ---- CROP (nếu không tắt) ----
    if not args.no_crop:
        imgA = tools.crop_image(imgA)
        imgB = tools.crop_image(imgB)
        imgC = tools.crop_image(imgC)

    # GIỮ LẠI ẢNH FRONT ĐỂ LẤY MÀU DA
    imgA_color = imgA.copy()   # <<--- QUAN TRỌNG

    # ---- CHUYỂN THÀNH TENSOR ----
    imgA_t = transforms.functional.to_tensor(imgA)
    imgB_t = transforms.functional.to_tensor(imgB)
    imgC_t = transforms.functional.to_tensor(imgC)

    input_tensor = torch.cat([imgA_t, imgB_t, imgC_t], dim=0).unsqueeze(0)
    input_tensor = input_tensor.to(device)

    # ---- LOAD MODEL ----
    model = VggEncoder()

    # Chỉ DataParallel khi thật sự có GPU và nhiều GPU
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    model = model.to(device)

    # ---- LOAD CHECKPOINT (tự loại bỏ module.) ----
    ckpt_path = os.path.join("data", "net.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint tại {ckpt_path}")

    cleaned_state = load_checkpoint_clean(ckpt_path, device)
    model.load_state_dict(cleaned_state, strict=True)

    model.eval()

    # ---- INFERENCE ----
    with torch.no_grad():
        start = time.time()
        preds = model(input_tensor)
        print("Inference time:", time.time() - start)

    # ---- DECODE 3D ----
    preds_np = preds[0].detach().cpu().numpy()
    faces3d = tools.preds_to_shape(preds_np)

    points = faces3d[0]   # (N, 3): x, y, z
    tri    = faces3d[1]   # (F, 3)

    # (tuỳ bạn: vẫn lưu bản không màu để so sánh)
    out_path_raw = os.path.join(args.save_dir, "shape2.ply")
    tools.write_ply(out_path_raw, points, tri)
    print("Saved mesh (no color) to:", out_path_raw)

    # ========= TÔ MÀU DA NGƯỜI TỪ ẢNH FRONT =========

    # 1) Lấy pose của view front (7 tham số đầu sau 228 coeff 3DMM)
    pose_front = preds_np[228:228+7]  # [rx, ry, rz, tx, ty, ?, s]
    R, t2d, s = tools.preds_to_pose(pose_front)

    # 2) Project từng vertex 3D lên ảnh 2D (giống cách tính kptA trong tools)
    proj = np.matmul(points, (s * R[:2, :]).T) + t2d.reshape(1, 2)  # (N, 2)
    proj[:, 1] = 224 - proj[:, 1]  # lật trục y như trong preds_to_shape

    # 3) Chuẩn bị ảnh front (224x224) để sampling màu
    img_np = np.array(imgA_color.resize((224, 224)))  # (H, W, 3), uint8
    h, w, _ = img_np.shape

    xs = np.clip(np.rint(proj[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.rint(proj[:, 1]).astype(int), 0, h - 1)

    # 4) Lấy màu tại (x, y) cho từng vertex
    colors = img_np[ys, xs, :]  # (N, 3), dtype=uint8

    # 5) Ghi ra PLY có màu da
    out_path_color = os.path.join(args.save_dir, "shape2_skin.ply")
    tools.write_ply(out_path_color, points, tri, colors=colors)
    print("Saved colored (skin) mesh to:", out_path_color)


if __name__ == "__main__":
    main()
