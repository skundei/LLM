import json
import os
from pathlib import Path
import urllib.request
cur_dir=os.path.dirname(os.path.abspath(__file__)) # 获取脚本的绝对路径后得到脚本的目录
cur_dir=Path(cur_dir)
file_path=cur_dir/"data"/"instruction-data.json"
url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
data_folder = cur_dir/"data"
data_folder.mkdir(parents=True, exist_ok=True)
def download_and_load_file(file_path,url):
    """下载数据集"""
    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data=response.read().decode("utf-8")
        with open(file_path,"w",encoding="utf-8") as file:
            file.write(text_data)
    with open(file_path,"r") as file:
        data=json.load(file)
    return data
data=download_and_load_file(file_path,url)

def format_input(entry):
    """实现提示词格式函数"""
    instruction_text=(
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text=f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text+input_text

# model_input=format_input(data[50])
# desired_response=f"\n\n### Response:\n{data[50]['output']}"
# print(model_input+desired_response)

train_portion=int(len(data)*0.85)
test_portion=int(len(data)*0.1)
val_portion=len(data)-train_portion-test_portion

train_data=data[:train_portion]
test_data=data[train_portion:train_portion+test_portion]
val_data=data[train_portion+test_portion:]

import torch
from torch.utils.data import Dataset,DataLoader
class InstructionDataset(Dataset):
    def __init__(self,data,tokenizer):
        self.data=data
        self.encoded_texts=[]
        for entry in data:
            instruction_plus_input=format_input(entry)
            response_text=f"\n\n### Response:\n{entry['output']}"
            full_text=instruction_plus_input+response_text
            self.encoded_texts.append(tokenizer.encode(full_text))
    def __getitem__(self, index):
        return self.encoded_texts[index]
    def __len__(self):
        return len(self.data)

import tiktoken
tokenizer=tiktoken.get_encoding("gpt2")
# val=InstructionDataset(val_data,tokenizer)
# print(val.encoded_texts[0])
# 批聚合函数，自定义如何将多个样本合并成一个batch ,batch是必要的参数
def custom_collate_fn(batch,pad_token_id=50256,
                      ignore_index=-100,allowed_max_length=None,device="cpu"):
    batch_max_length=max(len(item)+1 for item in batch)
    inputs_1st,targets_1st=[],[]
    for item in batch:
        new_item=item.copy()
        new_item+=[pad_token_id]
        padded=(new_item+[pad_token_id]*(batch_max_length-len(new_item)))
        inputs=torch.tensor(padded[:-1])
        targets=torch.tensor(padded[1:])
        mask=targets==pad_token_id
        indices=torch.nonzero(mask).squeeze()  # nonzero返回的形状为（0的个数，表示唯一的元素所需要的维数),squeeze将所有维度为1的维度去掉
        if indices.numel()>1:
            targets[indices[1:]]=ignore_index
        if allowed_max_length is not None:
            inputs=inputs[:allowed_max_length]
            targets=targets[:allowed_max_length]
        inputs_1st.append(inputs)
        targets_1st.append(targets)
    inputs_tensor=torch.stack(inputs_1st).to(device)
    targets_tensor=torch.stack(targets_1st).to(device)
    return inputs_tensor,targets_tensor

device="cuda" if torch.cuda.is_available() else "cpu"
from functools import partial
custom_collated_fn=partial(custom_collate_fn,device=device,allowed_max_length=1024)
from torch.utils.data import DataLoader
num_workers=0
batch_size=8
torch.manual_seed(123)
train_dataset=InstructionDataset(train_data,tokenizer)
train_loader=DataLoader(
    train_dataset,
    batch_size=batch_size,
    collate_fn=custom_collated_fn,
    shuffle=True,
    drop_last=True,
    num_workers=num_workers
)
val_dataset=InstructionDataset(val_data,tokenizer)
val_loader=DataLoader(
    val_dataset,
    batch_size=batch_size,
    collate_fn=custom_collated_fn,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers
)
test_dataset=InstructionDataset(test_data,tokenizer)
test_loader=DataLoader(
    test_dataset,
    batch_size=batch_size,
    collate_fn=custom_collated_fn,
    drop_last=False,
    shuffle=False,
    num_workers=num_workers
)