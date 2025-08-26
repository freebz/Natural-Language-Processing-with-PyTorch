# 코드 4-4 MLP 분류기로 확률 출력하기(apply_softmax = True)

y_output = mlp(x_input, apply_softmax=True)
describe(y_output)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 4])
# 값: 
# tensor([[0.2267, 0.2677, 0.2283, 0.2773],
#         [0.2713, 0.2400, 0.2135, 0.2752]])