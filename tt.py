import scipy.io as sio

print("shape.mat keys:", sio.loadmat("./data/Model_Shape.mat").keys())
print("expr.mat keys:", sio.loadmat("./data/Model_Expression.mat").keys())
