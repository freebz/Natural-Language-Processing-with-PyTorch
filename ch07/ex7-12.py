# 코드 7-12 파이토치에서 그레이디언트 클리핑 적용하기

# 시퀀스 모델 정의
model = ..
# 손실 함수 정의
loss_function = ..

# 훈련 반복
for _ in ...:
    ...
    model.zero_grad()
    output, hidden = model(data, hidden)
    loss = loss_function(output, targets)
    loss.backward()
    torch.nn.utils.clip_grad_norm(model.parameters(), 0.25)