# 코드 2-3 표제어 추출: 단어를 표제어로 바꿉니다.

import spacy
nlp = spacy.load('en')
doc = nlp(u"he was running late")
for token in doc:
    print('{} --> {}'.format(token, token.lemma_))

# he --> he
# was --> be
# running --> run
# late --> late