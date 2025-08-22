# 코드 1-14 텐서의 선형 대수 계산: 행렬 곱셈

import torch
x1 = torch.arange(6).view(2, 3)
describe(x1)

# 타입: torch.LongTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0, 1, 2],
#         [3, 4, 5]])

x2 = torch.ones(3, 2)
x2[:, 1] += 1
describe(x2)

# 타입: torch.FloatTensor
# 크기: torch.Size([3, 2])
# 값: 
# tensor([[1., 2.],
#         [1., 2.],
#         [1., 2.]])

describe(torch.mm(x1.float(), x2))


# 타입: torch.FloatTensor
# 크기: torch.Size([2, 2])
# 값: 
# tensor([[ 3.,  6.],
#         [12., 24.]])