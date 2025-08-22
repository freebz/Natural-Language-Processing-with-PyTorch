# 코드 1-16 CUDA 텐서 만들기

import torch
print (torch.cuda.is_available())
# print (torch.backends.mps.is_available())

# True

# 바람직한 방법: 장치에 무관한 텐서 초기화
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print (device)

# cuda


x = torch.rand(3, 3).to(device)
describe(x)

# 타입: torch.cuda.FloatTensor
# 크기: torch.Size([3, 3])
# 값: 
# tensor([[0.5307, 0.4951, 0.8921],
#         [0.4799, 0.7448, 0.1890],
#         [0.5215, 0.1958, 0.5574]], device='cuda:0')