# 코드 2-5 명사구(NP) 부분 구문 분석

import spacy
nlp = spacy.load('en')
doc = nlp(u"Mary slapped the green witch.")
for chunk in doc.noun_chunks:
    print('{} - {}'.format(chunk, chunk.label_))

# Mary - NP
# the green witch - NP