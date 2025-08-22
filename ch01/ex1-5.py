# 코드 1-5 filled() 메서드 사용하기

import torch
describe(torch.zeros(2, 3))
x = torch.ones(2, 3)
describe(x)
x.fill_(5)
describe(x)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0., 0., 0.],
#         [0., 0., 0.]])
# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[1., 1., 1.],
#         [1., 1., 1.]])
# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[5., 5., 5.],
#         [5., 5., 5.]])