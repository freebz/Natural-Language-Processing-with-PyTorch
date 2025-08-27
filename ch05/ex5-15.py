# 코드 5-15 사전 훈련된 임베딩을 사용하는 CNN NewsClassifier의 매개변수

args = Namespace(
    # 날짜와 경로 정보
    news_csv="data/ag_news/rews_with_splits.csv",
    vectorizer_file="vectorizer.json",
    model_state_file="model.pth",
    save_dir="model_storage/ch5/document_classification",
    # 모델 하이퍼파라미터
    glove_filepath='data/glove/glove.6B.100M.txt',
    use_glove=False,
    embedding_size=100,
    hidden_dim=100,
    num_channels=100,
    # 훈련 하이퍼파라미터
    seed=1337,
    learning_rate=0.001,
    dropout_p=0.1,
    batch_size=128,
    num_epochs=100,
    early_stopping_criteria=5,
    # 실행 옵션은 주피터 노트북을 참고하세요.
)