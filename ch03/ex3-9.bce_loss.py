# 코드 3-9 이진 크로스 엔트로피 손실

bce_loss = nn.BCELoss()
sigmoid = nn.Sigmoid()
probabilities = sigmoid(torch.randn(4, 1, requires_grad=True))
targets = torch.tensor([1, 0, 1, 0], dtype=torch.float32).view(4, 1)
loss = bce_loss(probabilities, targets)
print(probabilities)
print(loss)

# tensor([[0.7252],
#         [0.7750],
#         [0.8103],
#         [0.5366]])
# tensor(0.6981)