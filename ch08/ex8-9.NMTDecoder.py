# 코드 8-9 정방향 계산에 샘플링 과정(굻은체)가 있는 디코더

class NMTDecoder(nn.Module):
    def __init__(self, num_embeddings, mebedding_size, bos_index):
        super(NMTDecoder, self).__init__()
        # ... 다른 초기화 코드 ...
        
        # 임의로 설정합니다: 작은 정수값이면 충분합니다.
        self._sampling_temperature = 3
    
    def forward(self, encoder_state, initial_hidden_state, target_sequence,
                sample_probability=0.0):
        if target_sequence is None:
            sample_probability = 1.0
        else:
            # 가정: 첫 번째 차원은 배치 차원입니다
            # 즉 입력은 (Batch, Seq)
            # 시퀀스에 대해 반복해야 하므로 (Seq, Batch)로 차원을 바꿉니다
            target_sequence = target_sequence.permute(1, 0)
            output_sequence = target_sequence.size(0)

        # ... 이전과 같습니다

        output_sequence_size = target_sequence.size(0)
        for i in range(output_sequence_size):
            # 샘플링 여부를 나타내는 불리언 변수
            use_sample = np.random() < sample_probability
            if not use_sample:
                y_t_index = target_sequence[i]

            # 1단계: 단어를 임베딩하고 이전 문맥과 연결합니다
            # ... 코드 생략
            # 2단계: GRU를 적용하고 새로운 은닉 벡터를 얻습니다
            # ... 코드 생략
            # 3단계: 현재 은닉 상태를 사용해 인코더의 상태를 주목합니다
            # ... 코드 생략
            # 4단계: 현제 은닉 상태와 문맥 벡터를 사용해 다음 단어를 예측합니다
            prediction_vector = torch.cat((context_vectors, h_t), dim=1)
            score_for_y_t_index = self.classifier(prediction_vector)
            # 추가: use_sample이 True이면 샘플링을 수행합니다.
            if use_sample:
                # 샘플링 온도는 더 뾰족한 분포를 만듭니다
                p_y_index = F.softmax(score_for_y_t_index *
                                      self._sampling_temperature, dim=1)
                # 방법 1: 가장 확률이 높은 단어를 선택합니다
                # _, y_t_index = torch.max(p_y_t_index, 1)
                # 방법 2: 다항 분포에서 샘플링합니다
                y_t_index = torch.multinomial(p_y_index, 1).squeeze()
            
            # 부가 작업: 예측 성능 점수를 기록합니다
            output_vectors.append(score_for_y_t_index)
            output_vectors = torch.stack(output_vectors).permute(1, 0, 2)

            return output_vectors