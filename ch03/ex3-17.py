# 코드 3-17 데이터셋에서 미니배치 생성하기

from torch.utils.data import DataLoader

def generate_batches(dataset, batch_size, shuffle=True,
                     drop_last=True, device="cpu"):
  
    """
    파이토치 DataLoader를 감싸는 제너레이터 함수.
    각 텐서를 지정된 장치로 이동합니다.
    """
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size,
                            shuffle=shuffle, drop_last=drop_last)
    
    for data_dict in dataloader:
        out_data_dict = {}
        for name, tensor in data_dict_items():
            out_data_dict[name] = data_dict[name].to(device)
        yield out_data_dict