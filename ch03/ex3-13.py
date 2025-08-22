# 코드 3-13 최소한의 데이터 정제 작업

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"([.,!?])", r" \1", text)
    text = re.sub(r"[^a-zA-Z.,!?]+", r" ", text)

final_reviews.review = final_reviews.review.apply(preprocess_text)