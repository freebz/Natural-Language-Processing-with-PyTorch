# 코드 4.10 훈련 반복 코드의 일부

# 훈편 과정은 5단계입니다

# --------------------------
# 1단계. 그레이디언트를 0으로 초기화합니다
optimizer.zero_grad()

# 2단계. 출력을 계산합니다
y_pred = classifier(batch_dict['x_surname'])

# 3단계. 손실을 계산합니다
loss = loss_func(y_pred, batch_dict['y_nationality'])
loss_batch = loss.to("cpu").item()
running_loss += (loss_batch - running_loss) / (batch_index + 1)

# 4단계. 손실을 사용해 그레이디언트를 계산합니다
loss.backward()

# 5단계. 옵티마이저로 가중치를 업데이트합니다
optimizer.step()