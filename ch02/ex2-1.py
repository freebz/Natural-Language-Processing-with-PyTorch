# 코드 2-1 텍스트 토큰화

import spacy
# nlp = spacy.load('en')
nlp = spacy.load("en_core_web_sm")
text = "Mary, don't slap the green witch"
print([str(token) for token in nlp(text.lower())])

# ['mary', ',', 'do', "n't", 'slap', 'the', 'green', 'witch']

from nltk.tokenize import TweetTokenizer
tweet=u"Snow White and the Seven Degress #MakeAMovieCold@midnight:-)"
tokenizer = TweetTokenizer()
print(tokenizer.tokenize(tweet.lower()))

# ['snow', 'white', 'and', 'the', 'seven', 'degress', '#makeamoviecold', '@midnight', ':-)']