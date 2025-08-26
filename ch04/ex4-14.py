# 코드 4-14 인공 데이터와 Conv1d 클래스

batch_size = 2
one_hot_size = 10
sequence_width = 7
data = torch.randn(batch_size, one_hot_size, sequence_width)
conv1 = Conv1d(in_channels=one_hot_size, out_channels=16,
               kernel_size=3)
intermediate1 = conv1(data)
print(data.size())
print(intermediate1.size())

# torch.Size([2, 10, 7])
# torch.Size([2, 16, 5])