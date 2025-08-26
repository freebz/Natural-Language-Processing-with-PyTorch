# 코드 4-3 랜덤한 입력으로 MLP 테스트하기

def describe(x):
    print("타입: {}".format(x.type()))
    print("크기: {}".format(x.shape))
    print("값: \n{}".format(x))

x_input = torch.rand(batch_size, input_dim)
describe(x_input)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 3])
# 값: 
# tensor([[0.0491, 0.8206, 0.1733],
#         [0.4487, 0.0576, 0.2485]])

y_output = mlp(x_input, apply_softmax=False)
describe(y_output)

# 타입: torch.FloatTensor
# 크기: torch.Size([2, 4])
# 값: 
# tensor([[ 0.0047,  0.1707,  0.0117,  0.2061],
#         [ 0.2210,  0.0987, -0.0186,  0.2354]])