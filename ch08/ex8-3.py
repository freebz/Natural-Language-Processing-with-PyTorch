# 코드 8-3 NMT 예제를 위한 미니배치 생성하기

def generate_nmt_batches(dataset, batch_size, shuffle=True,
                         drop_last=True, device="cpu"):
    """ 파이토치 DataLoader을 감싸는 제너레이터 함수. NMT 버전 """
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size,
                            shuffle=shuffle, drop_last=drop_last)
    
    for data_dict in dataloader:
        lengths = data_dict['x_source_length'].numpy()
        sorted_length_indices = lengths.argsort()[::-1].toList()

        out_data_dict = {}
        for name, tensor in data_dict.items():
            out_data.dict[name] = data_dict[name][sorted_length_indices].to(device)
        yield out_data_dict