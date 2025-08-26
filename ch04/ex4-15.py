# 코드 4-15 데이터에 반복 적용한 합성곱

conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3)
conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)

intermediate2 = conv2(intermediate1)
intermediate3 = conv3(intermediate2)

print(intermediate2.size())
print(intermediate3.size())

# torch.Size([2, 32, 3])
# torch.Size([2, 64, 1])

y_output = intermediate3.squeeze()
print(y_output.size())

# torch.Size([2, 64])