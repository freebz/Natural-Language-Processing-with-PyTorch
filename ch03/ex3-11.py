# 코드 3-11 퍼셉트론과 이진 분류를 위한 지도 학습 훈련 반복

# 각 에포크는 전체 훈련 데이터를 사용합니다.
for epoch_i in range(n_epochs):
    # 내부 반복은 데이터셋에 있는 배치에 대해 수행됩니다
    for batch_i in range(n_batches):
        
        # 0단계: 데이터 가져오기
        x_data, y_target = get_toy_data(batch_size)

        # 1단계: 그레이디언트 초기화
        perceptron.zero_grad()

        # 2단계: 모델의 정방향 계산 수행하기
        y_pred = perceptron(x_data, apply_sigmoid=True)

        # 3단계: 최적하려는 손실 계산하기
        loss = bce_loss(y_pred, y_target)

        # 4단계: 손실 신호를 거꾸로 전파하기
        loss.backward()
        
        # 5단계: 옵티마이저로 업데이트하기
        optimizer.step()