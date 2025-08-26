# 코드 4-2 MLP 객체 생성

batch_size = 2 # 한 번에 입력할 샘플 개수
input_dim = 3
hidden_dim = 100
output_dim = 4

# 모델 생성
mlp = MultilayerPerceptron(input_dim, hidden_dim, output_dim)
print(mlp)

# MultilayerPerceptron(
#   (fc1): Linear(in_features=3, out_features=100, bias=True)
#   (fc2): Linear(in_features=100, out_features=4, bias=True)
#   (relu): ReLU()
# )