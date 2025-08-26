# 코드 4-16 특성 벡터를 줄이는 두 가지 추가 방법

# 특성 벡터를 줄이는 방법 2
print(intermediate1.view(batch_size, -1).size())

# 특성 벡터를 줄이는 방법 2
print(torch.mean(intermediate1, dim=2).size())
# print(torch.max(intermediate1, dim=2).size())
# print(torch.sum(intermediate1, dim=2).size())

# torch.Size([2, 80])
# torch.Size([2, 16])