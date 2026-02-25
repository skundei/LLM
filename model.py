import torch
import torch.nn as nn
from config import GPT_CONFIG_124M


class MultiHeadAttention(nn.Module):  # 多头自注意力机制
    """用于实现多头注意力机制的类"""
    def __init__(self,d_in,d_out,context_length,dropout,num_heads,qkv_bias=False):
        """初始化方法"""
        super().__init__()
        assert (d_out%num_heads==0), "d_out must be divisible by num_heads"

        self.d_out=d_out
        self.num_heads=num_heads
        self.head_dim=d_out //num_heads
        self.W_query=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_key=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_value=nn.Linear(d_in,d_out,bias=qkv_bias)
        self.out_proj=nn.Linear(d_out,d_out)
        self.dropout=nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length,context_length),diagonal=1)
        )
    
    def forward(self,x):
        b,num_tokens,d_in=x.shape
        keys=self.W_key(x)
        queries=self.W_query(x)
        values=self.W_value(x)

        keys=keys.view(b,num_tokens,self.num_heads,self.head_dim)
        queries=queries.view(b,num_tokens,self.num_heads,self.head_dim)
        values=values.view(b,num_tokens,self.num_heads,self.head_dim)

        keys=keys.transpose(1,2)
        queries=queries.transpose(1,2)
        values=values.transpose(1,2)
        attn_scores=queries@keys.transpose(2,3)
        mask_bool=self.mask.bool()[:num_tokens,:num_tokens]
        attn_scores.masked_fill_(mask_bool,-torch.inf)

        attn_weights=torch.softmax(attn_scores/keys.shape[-1]**0.5,dim=-1)
        attn_weights=self.dropout(attn_weights)
        context_vec=(attn_weights@values).transpose(1,2)
        context_vec=context_vec.contiguous().view(b,num_tokens,self.d_out)
        context_vec=self.out_proj(context_vec)
        return context_vec

        

# torch.manual_seed(123)
# batch=torch.randn(2,6,4)
# batch_size,context_length,d_in=batch.shape
# d_out=4
# mha=MultiHeadAttention(d_in,d_out,context_length,0.0,num_heads=2)
# for name,param in mha.named_parameters():
#     print(name,param)
class GELU(nn.Module):  # 激活函数
    def __init__(self):
        super().__init__()
    def forward(self,x):
        return 0.5*x*(1+torch.tanh(torch.sqrt(torch.tensor(2.0/torch.pi))*(x+0.044715*torch.pow(x,3))))

class FeedForward(nn.Module):  # 前馈层
    def __init__(self,cfg):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Linear(cfg["emb_dim"],4*cfg["emb_dim"]),
            GELU(),
            nn.Linear(4*cfg["emb_dim"],cfg["emb_dim"])
        )
    def forward(self,x):
        return self.layers(x)
    
class LayerNorm(nn.Module):
    def __init__(self,emb_dim):
        super().__init__()
        self.eps=1e-5
        self.scale=nn.Parameter(torch.ones(emb_dim))
        self.shift=nn.Parameter(torch.zeros(emb_dim))

    def forward(self,x):
        mean=x.mean(dim=-1,keepdim=True)
        var=x.var(dim=-1,keepdim=True,unbiased=False)
        norm_x=(x-mean)/torch.sqrt(var+self.eps)
        return self.scale*norm_x+self.shift


class TransformerBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.att=MultiHeadAttention(d_in=cfg["emb_dim"],
                                    d_out=cfg["emb_dim"],
                                    context_length=cfg["context_length"],
                                    num_heads=cfg["n_heads"],
                                    dropout=cfg["drop_rate"],
                                    qkv_bias=cfg["qkv_bias"])
        self.ff=FeedForward(cfg)
        self.norm1=LayerNorm(cfg["emb_dim"])
        self.norm2=LayerNorm(cfg["emb_dim"])
        self.drop_shortcut=nn.Dropout(cfg["drop_rate"])
    
    def forward(self,x):
        shortcut=x
        x=self.norm1(x)
        x=self.att(x)
        x=self.drop_shortcut(x)
        x=x+shortcut

        shortcut=x
        x=self.norm2(x)
        x=self.ff(x)
        x=self.drop_shortcut(x)
        x=x+shortcut
        return x
    
class GPTModel(nn.Module):   # GPT模型
    """GPT模型"""
    def __init__(self,cfg):
        super().__init__()
        self.tok_emb=nn.Embedding(cfg["vocab_size"],cfg["emb_dim"])
        self.pos_emb=nn.Embedding(cfg["context_length"],cfg["emb_dim"])
        self.drop_emb=nn.Dropout(cfg["drop_rate"])

        self.trf_blocks=nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm=LayerNorm(cfg["emb_dim"])
        self.out_head=nn.Linear(cfg["emb_dim"],cfg["vocab_size"],bias=False)

    def forward(self,in_idx):
        batch_size,seq_len=in_idx.shape
        tok_embeds=self.tok_emb(in_idx)

        pos_embeds=self.pos_emb(torch.arange(seq_len,device=in_idx.device))
        x=tok_embeds+pos_embeds
        x=self.drop_emb(x)
        x=self.trf_blocks(x)
        x=self.final_norm(x)
        logits=self.out_head(x)
        return logits
    
# torch.manual_seed(123)
# batch=torch.randint(1,6000,size=(2,6))
# print(batch)

# model=GPTModel(cfg=GPT_CONFIG_124M)     计算参数的数量
# total_params=sum(param.numel() for param in model.parameters())
# print(total_params)

# out=model(batch)
# print(out.shape)
# print(out)
# def generate_text_simple(model,idx,max_new_tokens,context_size):
#     for _ in range(max_new_tokens):
#         idx_cond=idx[:,-context_size:]
#         with torch.no_grad():
#             logits=model(idx_cond)
        
#         logits=logits[:,-1,:]
#         probas=torch.softmax(logits,dim=-1)
#         idx_next=torch.argmax(probas,dim=-1,keepdim=True)
#         idx=torch.cat((idx,idx_next),dim=1)
#     return idx

# model=GPTModel(GPT_CONFIG_124M)

# text="Hello, I am"
# import torch
# import tiktoken
# tokenizer=tiktoken.get_encoding("gpt2")
# encoded=tokenizer.encode(text)
# encoded_tensor=torch.tensor(encoded).unsqueeze(0)
# print(encoded_tensor)
# model.eval()  # 调整为测试模式
# context_size=6
# out=generate_text_simple(model,idx=encoded_tensor,max_new_tokens=10,context_size=GPT_CONFIG_124M["context_length"])
# print(tokenizer.decode(out.squeeze(0).tolist()))