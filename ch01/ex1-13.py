# 코드 1-13 텐서 연결

import torch
x = torch.arange(6).view(2,3)
describe(x)

# 타입: torch.LongTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0, 1, 2],
#         [3, 4, 5]])

describe(torch.cat([x, x], dim=0))

# 타입: torch.LongTensor
# 크기: torch.Size([4, 3])
# 값: 
# tensor([[0, 1, 2],
#         [3, 4, 5],
#         [0, 1, 2],
#         [3, 4, 5]])

describe(torch.cat([x, x,], dim=1))

# 타입: torch.LongTensor
# 크기: torch.Size([2, 6])
# 값: 
# tensor([[0, 1, 2, 0, 1, 2],
#         [3, 4, 5, 3, 4, 5]])

describe(torch.stack([x, x]))

# 타입: torch.LongTensor
# 크기: torch.Size([2, 2, 3])
# 값: 
# tensor([[[0, 1, 2],
#          [3, 4, 5]],
#
#         [[0, 1, 2],
#          [3, 4, 5]]])