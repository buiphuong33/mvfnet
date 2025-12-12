import scipy.io as sio
import numpy as np
import trimesh

SHAPE_MAT = "./data/Model_Shape.mat"
EXP_MAT   = "./data/Model_Expression.mat"

shape_data = sio.loadmat(SHAPE_MAT)
expr_data  = sio.loadmat(EXP_MAT)

mu_shape = shape_data["mu_shape"]     # (3N, 1)
w_shape  = shape_data["w"]            # (3N, 199)
tri      = shape_data["tri"]          # chú ý: TA CHƯA -1 VỘI

mu_exp   = expr_data["mu_exp"]        # (3N, 1)
w_exp    = expr_data["w_exp"]         # (3N, 29)

print("mu_shape:", mu_shape.shape)
print("mu_exp:",   mu_exp.shape)
print("tri:",      tri.shape)

# 👉 Kiểm tra tri có đang 1-based hay 0-based
print("tri min:", tri.min(), "max:", tri.max())

# Nếu tri.min() == 1 → 1-based, phải -1
# Nếu tri.min() == 0 → 0-based, KHÔNG ĐƯỢC -1

if tri.min() == 1:
    tri = tri - 1

# Dựng mặt trung bình: mu_shape + mu_exp (tùy model, có khi mu_exp là 0)
vertices = (mu_shape + mu_exp).reshape(-1, 3).astype(np.float32)

mesh = trimesh.Trimesh(vertices, tri)
mesh.export("mean_face.ply")
print("Saved mean_face.ply")
