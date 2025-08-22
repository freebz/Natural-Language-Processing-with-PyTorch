# 코드 1-17 CUDA 텐서와 CPU 텐서 더하기

y = torch.rand(3, 3)
x + y

# Traceback (most recent call last):
#   File "<python-input-39>", line 3, in <module>
#     x + y
#     ~~^~~
# RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!

cpu_device = torch.device("cpu")
y = y.to(cpu_device)
x = x.to(cpu_device)
x + y

# tensor([[1.3722, 0.7843, 0.9787],
#         [1.3858, 1.3561, 0.3277],
#         [1.3510, 0.3561, 1.0589]])