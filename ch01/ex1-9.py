# 코드 1-9 텐서 연산: 덧셈

import torch
x = torch.randn(2, 3)
describe(x)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[-1.2021, -0.6573,  0.0292],
#         [-0.1202, -1.2432, -1.8980]])

describe(torch.add(x, x))

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[-2.4041, -1.3146,  0.0583],
#         [-0.2404, -2.4864, -3.7961]])

describe(x + x)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[-2.4041, -1.3146,  0.0583],
#         [-0.2404, -2.4864, -3.7961]])