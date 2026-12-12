import math
import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.n1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.proj = nn.Linear(width, width)
        self.n2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width))

    def forward(self, x):
        b,t,d = x.shape
        q,k,v = self.qkv(self.n1(x)).view(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.proj(a.transpose(1,2).reshape(b,t,d))
        return x + self.ff(self.n2(x))

class LM(nn.Module):
    def __init__(self, vocab, context, width, heads, layers):
        super().__init__()
        self.emb = nn.Embedding(vocab,width)
        self.pos = nn.Embedding(context,width)
        self.blocks = nn.Sequential(*(Block(width,heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width,vocab,bias=False)
        self.apply(self._init)
        self.head.weight = self.emb.weight
        for block in self.blocks:
            nn.init.normal_(block.proj.weight,std=.02/math.sqrt(2*layers))
            nn.init.normal_(block.ff[-1].weight,std=.02/math.sqrt(2*layers))

    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if isinstance(m,nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self,x):
        return self.head(self.norm(self.blocks(self.emb(x)+self.pos(torch.arange(x.shape[1],device=x.device)))))
