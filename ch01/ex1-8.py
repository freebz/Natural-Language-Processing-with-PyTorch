# 코드 1-8 텐서 속성

x = torch.FloatTensor([[1, 2, 3],
                       [4, 5, 6]])
describe(x)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[1., 2., 3.],
#         [4., 5., 6.]])

x = x.long()
describe(x)

# 타입: torch.LongTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[1, 2, 3],
#         [4, 5, 6]])

x = torch.tensor([[1, 2, 3],
                  [4, 5, 6]], dtype=torch.int64)
describe(x)

# 타입: torch.LongTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[1, 2, 3],
#         [4, 5, 6]])

x = x.float()
describe(x)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[1., 2., 3.],
#         [4., 5., 6.]])