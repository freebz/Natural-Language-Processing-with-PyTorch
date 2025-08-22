# 코드 2-4 품사 태깅

import spacy
nlp = spacy.load('en')
doc = nlp(u"Mary slapped the green witch.")
for token in doc:
    print('{} - {}'.format(token, token.pos_))

# Mary - PROPN
# slapped - VERB
# the - DET
# green - PROPN
# witch - PROPN
# . - PUNCT