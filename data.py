import urllib.request
import os
if not os.path.exists("./the-verdict.txt"):
    file_path="the-verdict.txt"
    url=("https://raw.githubusercontent.com/rasbt/"
         "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
         "the-verdict.txt")
    urllib.request.urlretrieve(url,file_path)
with open("the-verdict.txt","r",encoding="utf-8") as f:
    raw_text=f.read()

import tiktoken # 分词器
# tokenizer=tiktoken.get_encoding("gpt2")


import torch
from torch.utils.data import DataLoader,Dataset
class GPTdatasetV1(Dataset):
    def __init__(self,txt:str,tokenizer,max_length:int,stride:int):
        super().__init__()
        self.input_ids=[]
        self.target_ids=[]
        token_ids=tokenizer.encode(txt)
        for i in range(0,len(token_ids)-max_length,stride):
            input_chunk=token_ids[i:i+max_length]
            output_chunk=token_ids[i+1:i+max_length+1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(output_chunk))
        
    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx],self.target_ids[idx]



def creat_dataloader_v1(txt:str,batch_size,max_length,stride,shuffle=True,drop_last=True,num_works=0):
    tokenizer=tiktoken.get_encoding("gpt2")
    dataset=GPTdatasetV1(txt,tokenizer,max_length,stride)
    dataloader=DataLoader(dataset,
                          batch_size=batch_size,
                          shuffle=shuffle,
                          drop_last=drop_last,
                          num_workers=num_works)
    return dataloader

# dataloader=creat_dataloader_v1(raw_text,batch_size=2,max_length=10,stride=1,shuffle=False)
# data_iter=iter(dataloader)
# first_batch=next(data_iter)
# print(type(first_batch))
# for batch_data,batch_target in dataloader:
#     print(batch_data)
#     print(batch_target)
#     break