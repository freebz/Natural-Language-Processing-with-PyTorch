# 코드 6-6 RNN 기반의 SurnameClassifier 매개변수

args = Namespace(
    # 날짜와 경로 정보
    surname_csv="data/surnames/surnames_with_splits.csv",
    vectorizer_file="vectorizer.json",
    model_state_file="model.pth"
    save_dir="model_storage/ch6/surname_classification",
    # 모델 하이퍼파라미터
    char_embedding_size=100,
    rnn_hidden_size=64,
    # 훈련 하이퍼파라미터
    num_epochs=100,
    learning_rate=1e-3,
    batch_size=64
    seed=1337,
    early_stopping_criteria=5,
    # 실행 옵션은 주피터 노트북을 참고하세요.
)