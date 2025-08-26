# 코드 4-22 배치 정규화의 Conv1D 층 사용하기

  # ...
   self.conv1 = nn.Conv1d(in_channels=1, out_channels=10,
                          kernel_size=5,
                          stride=1)
  self.conv1_bn = nn.BatchNorm1d(num_features=10)
  # ...

def forward(self, x):
  # ...
  x = F.relu(self.conv1(x))
  x = self.conv1_bn(x)
  # ...