# 코드 1-10 차원별 텐서 연산

import torch
x = torch.arange(6)
describe(x)

# 타입: torch.LongTensor
# 크기: torch.Size([6])
# 값: 
# tensor([0, 1, 2, 3, 4, 5])

x = x.view(2, 3)
describe(x)

# 타입: torch.LongTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0, 1, 2],
#         [3, 4, 5]])

describe(torch.sum(x, dim=0))

# 타입: torch.LongTensor
# 크기: torch.Size([3])
# 값: 
# tensor([3, 5, 7])

describe(torch.sum(x, dim=1))

# 타입: torch.LongTensor
# 크기: torch.Size([2])
# 값: 
# tensor([ 3, 12])

describe(torch.transpose(x, 0, 1))

# 타입: torch.LongTensor
# 크기: torch.Size([3, 2])
# 값: 
# tensor([[0, 3],
#         [1, 4],
#         [2, 5]])