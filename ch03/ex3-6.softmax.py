# 코드 3-6 소프트맥스 활성화 함수

import torch.nn as nn
import torch

softmax = nn.Softmax(dim=1)
x_input = torch.randn(1, 3)
y_output = softmax(x_input)
print(x_input)
print(y_output)
print(torch.sum(y_output, dim=1))

# tensor([[-1.2736,  0.7771,  0.7881]])
# tensor([[0.0601, 0.4674, 0.4725]])
# tensor([1.])