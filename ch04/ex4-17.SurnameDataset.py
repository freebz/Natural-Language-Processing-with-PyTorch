# 코드 4-17 최대 성씨 길이를 전달하는 SurnameDataset

class SurnameDataset(Dataset):
    # 4.2절 '"예제: MLP로 성씨 분류하기(4.2절)'" 절의 구현...

    def __getitem__(self, index):
        row = self._target_df.iloc[index]

        surname_matrix = \
            self._vectorizer.vectorize(row.surname, self._max_seq_length)
        
        nationality_index = \
            self._vectorizer.nationality_vocab.lookup_token(row.nationality)
        
        return {'x_surname': surname_matrix,
                'y_nationality': nationality_index}