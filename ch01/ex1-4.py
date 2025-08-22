# 코드 1-4 랜덤하게 초기화한 텐서 만들기

import torch
describe(torch.rand(2, 3))   # 균등 분포
describe(torch.randn(2, 3))  # 표준 정규 분포

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0.6524, 0.1248, 0.7817],
#         [0.3756, 0.7779, 0.2493]])
# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[-1.6125,  0.2234, -0.5470],
#         [ 0.3535, -1.1272, -0.9029]])