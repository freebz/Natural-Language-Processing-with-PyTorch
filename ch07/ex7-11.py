# 코드 7-11 조건이 있는 SurnameGenerationModel의 샘플링 (출력의 일부)

for index in range(len(vectorizer.nationality_vocab)):
    nationality = vectorizer.nationality_vocab.lookup_index(index)

    print("{} 샘플: ".format(nationality))

    sampled_indices = sample_from_model(model=conditioned_model,
                                        vectorizer=vectorizer,
                                        nationalities=[index] * 3,
                                        temperature=0.7)
    
    for sampled_surname in decode_samples(sampled_indices,
                                          vectorizer):
        print("- " + sampled_surname)


# Arabic 샘플:
# - Khatso
# - Salbwa
# - Gadi
# Chinese 샘플:
# - Lie
# - Puh
# - Pian
# German 샘플:
# - Lenger
# - Schanger
# - Schumper
# Irish 샘플:
# - Mcochin
# - Corran
# - O'Baintin
# Russian 샘플:
# - Mahghatsunkov
# - Juhin
# - Karkovin
# Vietnamese 샘플:
# - Lo
# - Tham
# - Tou