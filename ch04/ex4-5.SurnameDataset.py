# 코드 4-5 SurnameDataset__getitem__() 구현

class SurnameDataset(Dataset):
    # [코드 3-14]와 구혐이 매우 비슷합니다.

    def __getitem__(self, index):
        row = self._target_df.iloc[index]

        surname_vector = \
            self._vectorizer.vectorize(row.surname)
        nationality_index = \
            self._vectorizer.nationality_vocab.lookup_token(row.nationality)
        
        return {'x_surname': surname_vector,
                'y_nationality': nationality_index}