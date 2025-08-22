# 코드 1-6 파이썬 리스트로 텐서를 만들고 초기화하기

x = torch.Tensor([[1, 2, 3],
                  [4, 5, 6]])
describe(x)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[1., 2., 3.],
#         [4., 5., 6.]])