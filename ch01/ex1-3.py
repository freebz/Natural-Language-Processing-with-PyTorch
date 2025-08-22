# 코드 1-3 파이토치에서 torch.Tensor로 텐서 만들기

def describe(x):
    print("타입: {}".format(x.type()))
    print("크기: {}".format(x.shape))
    print("값: \n{}".format(x))



import torch
describe(torch.Tensor(2, 3))

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0., 0., 0.],
#         [0., 0., 0.]])