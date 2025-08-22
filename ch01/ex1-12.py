# 코드 1-12 복잡한 인덱싱. 연속적이지 않은 텐서 인덱스 참조하기

indices = torch.LongTensor([0, 2])
describe(torch.index_select(x, dim=1, index=indices))

# 타입: torch.LongTensor
# 크기: torch.Size([2, 2])
# 값: 
# tensor([[0, 2],
#         [3, 5]])

indices = torch.LongTensor([0, 0])
describe(torch.index_select(x, dim=0, index=indices))

# 타입: torch.LongTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0, 1, 2],
#         [0, 1, 2]])

row_indices = torch.arange(2).long()
col_indices = torch.LongTensor([0, 1])
describe(x[row_indices, col_indices])

# 타입: torch.LongTensor
# 크기: torch.Size([2])
# 값: 
# tensor([0, 4])