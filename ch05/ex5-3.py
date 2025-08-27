# 코드 5-3 SAT 유추 작업에서 봤듯이 단어 임베딩은 많은 언어 관계를 인코딩합니다.

# 관계 1: 성별 명사와 대명사의 관계
embeddings.compute_and_print_analogy('man', 'he', 'woman')
# man : he :: woman : she

# 관계 2: 동사-명사 관계
embeddings.compute_and_print_analogy('fly', 'plane', 'sail')
# fly : plane :: sail : ship

# 관계 3: 명사-명사 관계
embeddings.compute_and_print_analogy('cat', 'kitten', 'dog')
# cat : kitten :: dog : pubby

# 관계 4: 상위어(Hypernymy) (더 넓은 범주)
embeddings.compute_and_print_analogy('blue', 'color', 'dog')
# blue : color :: dog : animal

# 관계 5: 부분에서 전체(Meronymy)
embeddings.compute_and_print_analogy('toe', 'foot', 'finger')
# toe : foot :: finger : hand

# 관계 6: 방식 차이(Troponymy)
embeddings.compute_and_print_analogy('talk', 'communicate', 'read')
# talk : communicate :: read : interpret

# 관계 7: 전체 의미 표현(Metonymy) (관습 / 인물)
embeddings.compute_and_print_analogy('blue', 'democrat', 'red')
# blue : democrat :: red : republican

# 관계 8: 비교급
embeddings.compute_and_print_analogy('fast', 'fastest', 'young')
# fast : fastest :: young : youngest