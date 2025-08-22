# 코드 1-15 그래이디언트 연산을 할 수 있는 텐서 만들기

import torch
x = torch.ones(2, 2, requires_grad=True)
describe(x)
print(x.grad is None)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 2])
# 값: 
# tensor([[1., 1.],
#         [1., 1.]], requires_grad=True)
# True

y = (x + 2) * (x + 5) + 3
describe(y)
print(x.grad is None)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 2])
# 값: 
# tensor([[21., 21.],
#         [21., 21.]], grad_fn=<AddBackward0>)
# True

z = y.mean()
describe(z)
z.backward()
print(x.grad is None)

# 타입: torch.FloatTensor
# 크기: torch.Size([])
# 값: 
# 21.0
# False