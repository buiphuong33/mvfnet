import torch
import torch.nn as nn
from torchvision import transforms as T
from PIL import Image
import numpy as np
import scipy.io as sio
import trimesh


# ======================================
# 1. RESNET MODEL (GIỐNG LÚC TRAIN)
# ======================================
class MultiViewResNet(nn.Module):
    def __init__(self, target_dim):
        super().__init__()
        from torchvision import models
        self.backbone = models.resnet18(weights=None)

        old_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            in_channels=9,
            out_channels=old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=old_conv1.bias is not None,
        )

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, target_dim)

    def forward(self, x):
        return self.backbone(x)


# ======================================
# 2. FILE PATH
# ======================================
CHECKPOINT = "multiview_3dmm_resnet18.pth"
SHAPE_MAT = "./data/Model_Shape.mat"
EXP_MAT   = "./data/Model_Expression.mat"

TARGET_DIM = 199 + 29
SCALE_TARGET = 1000.0


# ======================================
# 3. TRANSFORM (GIỐNG LÚC TRAIN)
# ======================================
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

def preprocess(path):
    img = Image.open(path).convert("RGB")
    return transform(img)


# ======================================
# 4. LOAD MODEL
# ======================================
print("Loading model...")
model = MultiViewResNet(target_dim=TARGET_DIM)
state = torch.load(CHECKPOINT, map_location="cpu")
model.load_state_dict(state)
model.eval()
print("Model loaded!")


# ======================================
# 5. LOAD SHAPE + EXPRESSION 3DMM
# ======================================
print("Loading shape model...")
shape_data = sio.loadmat(SHAPE_MAT)
expr_data  = sio.loadmat(EXP_MAT)

mu_shape = shape_data["mu_shape"]         # (3N, 1)
w_shape  = shape_data["w"]                # (3N, 199)
tri      = shape_data["tri"] - 1          # convert to 0-based index

mu_exp   = expr_data["mu_exp"]            # (3N, 1)
w_exp    = expr_data["w_exp"]             # (3N, 29)

print("3DMM ready:")
print("mu_shape:", mu_shape.shape)
print("w_shape:",  w_shape.shape)
print("mu_exp:",   mu_exp.shape)
print("w_exp:",    w_exp.shape)
print("tri:",      tri.shape)


# ======================================
# 6. LOAD INPUT IMAGES
# ======================================
front = preprocess("./data/imgs/front.jpg")
left  = preprocess("./data/imgs/left.jpg")
right = preprocess("./data/imgs/right.jpg")

x = torch.cat([front, left, right], dim=0).unsqueeze(0)


# ======================================
# 7. PREDICT 3DMM PARAMETERS
# ======================================
print("Predicting parameters...")
with torch.no_grad():
    pred = model(x).numpy()[0]

pred = pred * SCALE_TARGET     # undo normalization

alpha_s = pred[:199]
alpha_e = pred[199:199+29]

print("Prediction done!")


# ======================================
# 8. RECONSTRUCT 3D MESH
# ======================================
print("Reconstructing face mesh...")

vertices = (
    mu_shape +
    w_shape @ alpha_s.reshape(-1,1) +
    w_exp @ alpha_e.reshape(-1,1)
).reshape(-1, 3).astype(np.float32)

mesh = trimesh.Trimesh(vertices, tri)
mesh.export("output_face.ply")

print("Saved output_face.ply!")
