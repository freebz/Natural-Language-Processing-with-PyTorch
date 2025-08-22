# 코드 1-11 텐서 슬라이싱과 인덱싱

import torch
x = torch.arange(6).view(2, 3)
describe(x)

# 타입: torch.LongTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0, 1, 2],
#         [3, 4, 5]])

describe(x[:1, :2])

# 타입: torch.LongTensor
# 크기: torch.Size([1, 2])
# 값: 
# tensor([[0, 1]])

describe(x[0, 1])

# 타입: torch.LongTensor
# 크기: torch.Size([])
# 값: 
# 1