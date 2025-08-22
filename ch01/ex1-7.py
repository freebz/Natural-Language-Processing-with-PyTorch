# 코드 1-7 넘파이로 텐서를 만들고 초기화하기

import torch
import numpy as np
npy = np.random.rand(2, 3)
describe(torch.from_numpy(npy))

# 타입: torch.DoubleTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0.7692, 0.1030, 0.0151],
#         [0.4496, 0.9521, 0.2274]], dtype=torch.float64)