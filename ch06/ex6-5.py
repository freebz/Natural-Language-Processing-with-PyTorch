# 코드 6-5 column_gather()를 사용해 각 시퀀스의 최종 출력 벡터를 추출합니다

def column_gather(y_out, x_lengths):
    """ y_out에 있는 각 데이터 포인트에서 마지막 벡터를 추출합니다
    
    매개변수:
        y_out (torch.FloatTensor, forch.cuda.FloatTensor)
            shape: (batch, sequence, feature)
        x_lengths (torch.LongTensor, torch.cuda.LongTensor)
            shape: (batch,)

    반환값:
        y_out (torch.FloatTensor, torch.cuda.FloatTensor)
            shape: (batch, feature)
    """
    x_lengths = x_lengths.long().detach().cpu().numpy() - 1

    out = []
    for batch_index, column_index in enumerate(x_lengths):
        out.append(y_out[batch_index, column_index])
    
    return torch.stack(out)