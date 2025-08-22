# 코드 3-24 분류기의 가중치 분석하기

# 가중치 정렬
fc1_weights = classifier.fc1.weight.detach()[0]
_, indices = torch.sort(fc1_weights, dim=0, descending=True)
indices = indices.numpy().tolist()

# 긍정적인 단어 상위 20개
print("긍정 리뷰에 영향을 미치는 단어:")
print("------------------------------")
for i in range(20):
    print(vectorizer.review_vocab.lookup_index(indices[i]))


# 긍정 리뷰에 영향을 미치는 단어:
# ------------------------------
# great
# awesome
# amazing
# love
# friendly
# delicious
# best
# excellent
# definitely
# perfect
# fantastic
# wonderful
# vegas
# favorite
# loved
# yummy
# fresh
# reasonable
# always
# recommed


# 부정적인 단어 상위 20개
print("부정 리뷰에 영향을 미치는 단어:")
print("------------------------------")
indices.reverse()
for i in range(20):
    print(vectorizer.review_vocab.lookup_index(indices[i]))


# 부정 리뷰에 영향을 미치는 단어:
# ------------------------------
# worst
# horrible
# mediocre
# terrible
# not
# rude
# bland
# disgusting
# dirty
# awful
# poor
# disappointing
# ok
# nonlocaloverpriced
# sorry
# nothing
# meh
# manager
# gross