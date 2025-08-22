# 코드 2-2 텍스트에서 n-그램 만들기

def n_grams(text, n):
    '''
    takes tokens or text, returns a list of n-grams
    '''
    return [text[i:i+n] for i in range(len(text)-n+1)]

cleaned = ['mary', ',', "n't", 'slap', 'green', 'witch', '.']
print(n_grams(cleaned, 3))

# [['mary', ',', "n't"],
#  [',', "n't", 'slap'],
#  ["n't", 'slap', 'green'],
#  ['slap', 'green', 'witch'],
#  ['green', 'witch', '.']]