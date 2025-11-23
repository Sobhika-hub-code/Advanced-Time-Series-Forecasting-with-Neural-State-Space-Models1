import torch,torch.nn as nn
class LSTM(nn.Module):
    def __init__(self,i,h,o):
        super().__init__();self.l=nn.LSTM(i,h,2,batch_first=True);self.f=nn.Linear(h,o)
    def forward(self,x):o,_=self.l(x);return self.f(o[:,-1])
