import urllib.request
import zipfile
import os
from pathlib import Path
import sys
cur_dir=os.path.dirname(os.path.abspath(__file__)) # 获取脚本的绝对路径后得到脚本的目录
cur_dir=Path(cur_dir)
parent_dir=cur_dir.parent
sys.path.append(str(parent_dir))
from config import model_configs

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
zip_path = cur_dir/"sms_spam_collection.zip"
extracted_path = cur_dir/"sms_spam_collection"
data_file_path = extracted_path/"SMSSpamCollection.tsv"

def download_and_unzip_spam_data(url,zip_path,extracted_path,data_file_path):
    if data_file_path.exists():
        print(f"{data_file_path} already exists. Skipping download and extraction.")
        return 
        # Downloading the file
    with urllib.request.urlopen(url) as response:
        with open(zip_path, "wb") as out_file:
            out_file.write(response.read())

    # Unzipping the file   解压文件到指定路径
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)

    # Add .tsv file extension
    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)   # 将文件名进行修改 也就是更换文件名的后缀 
    print(f"File downloaded and saved as {data_file_path}")

download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)

import pandas as pd
# 读取数据
df = pd.read_csv(data_file_path,sep="\t",header=None,names=["Label","Text"])
print(df["Label"].value_counts())
# print(df["Label"])
# print(df["Text"])

# 创建一个平衡的数据集
def creat_balanced_dataset(df):
    num_spam=df[df["Label"]=="spam"].shape[0]
    ham_subset=df[df["Label"]=="ham"].sample(num_spam,random_state=123)
    balanced_df=pd.concat([ham_subset,df[df["Label"]=="spam"]])
    return balanced_df

balanced_df=creat_balanced_dataset(df)
balanced_df["Label"]=balanced_df["Label"].map({"ham":0,"spam":1})   # 将"ham"和"spam"转化为0和1

def random_split(df,train_frac,validation_frac):
    # 打乱整个Dataframe
    df=df.sample(frac=1,random_state=123).reset_index(drop=True)  # 重新加载索引并去除原索引
    train_end=int(len(df)*train_frac)
    validation_end=train_end+int(len(df)*validation_frac)

    train_df=df[:train_end]
    validation_df=df[train_end:validation_end]
    test_df=df[validation_end:]

    return train_df,validation_df,test_df

train_df,validation_df,test_df = random_split(balanced_df,0.7,0.1)

# 定义文件夹路径
data_folder = cur_dir/"data"  # 当前目录下创建
# 或绝对路径：folder_path = Path("C:/path/to/new_folder")
# 创建文件夹（安全方式）
data_folder.mkdir(parents=True, exist_ok=True)  #自动创建所有需要的父目录 若文件夹已经存在则不用去管

train_path=data_folder/"train.csv"
validation_path=data_folder/"validation.csv"
test_path=data_folder/"test.csv"
if not train_path.exists():
    train_df.to_csv(train_path,index=None)
if not validation_path.exists(): 
    validation_df.to_csv(validation_path,index=None)
if not test_path.exists():
    test_df.to_csv(test_path,index=None)

import torch
from torch.utils.data import Dataset,DataLoader
# 构建数据集
class SpamDataset(Dataset):
    def __init__(self,csv_file,tokenizer,max_length=None,pad_token_id=50256):
        super().__init__()
        self.data=pd.read_csv(csv_file)
        self.encoded_texts=[tokenizer.encode(text) for text in self.data["Text"]]  # 将词元进行编码
        if max_length is None:  # 待分类句子的实际最大长度
            self.max_length=self._longest_encoded_length()
        else:  # 自己设置的最大长度
            self.max_length=max_length
            self.encoded_texts=[encoded_text[:self.max_length] for encoded_text in self.encoded_texts]

        self.encoded_texts=[encoded_text+[pad_token_id] * (self.max_length-len(encoded_text))   # 被处理好的数据
                            for encoded_text in self.encoded_texts]
    
    def __getitem__(self, index):
        encoded=self.encoded_texts[index]
        label=self.data.iloc[index]["Label"]
        return (torch.tensor(encoded,dtype=torch.long),
                torch.tensor(label,dtype=torch.long)
                )
    def __len__(self):
        return len(self.data)
    # 查找最长的文本长度
    def _longest_encoded_length(self):
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length=len(encoded_text)
            if encoded_length > max_length:
                max_length=encoded_length
        return max_length
import tiktoken # 分词器
tokenizer=tiktoken.get_encoding("gpt2")
train_dataset=SpamDataset(
    csv_file=train_path,
    max_length=None,
    tokenizer=tokenizer
)
val_dataset=SpamDataset(
    csv_file=validation_path,
    max_length=None,
    tokenizer=tokenizer
)
test_dataset=SpamDataset(
    csv_file=test_path,
    max_length=None,
    tokenizer=tokenizer
)
num_works=0
batch_size=8
torch.manual_seed(123)
train_loader=DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    drop_last=True,
    shuffle=True)
val_loader=DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    num_workers=num_works,
    drop_last=False,
    shuffle=False)   # 是否丢弃最后一组不完整的数据
test_loader=DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    num_workers=num_works,
    drop_last=False,
    shuffle=False)

# from model import GPTModel
# CHOOSE_MODEL="gpt2-small (124M)"
# INPUT_PROMPT="Every effort moves"
# BASE_CONFIG={
#     "vocab_size":50257,
#     "context_length":1024,
#     "drop_rate":0.0,
#     "qkv_bias":True
# }
# from generate_text import generate_text_simple,text_to_token_ids,token_ids_to_text
# import tiktoken # 分词器
# tokenizer=tiktoken.get_encoding("gpt2")
# BASE_CONFIG.update(model_configs[CHOOSE_MODEL])   # 将参数进行更新 ，注意这个地方是原地更新，返回值为None
# model=GPTModel(BASE_CONFIG)
# model.load_state_dict(torch.load("model.pth"))
# text_1="Every effort moves you"
# token_ids=generate_text_simple(model=model,
#                                idx=text_to_token_ids(text_1,tokenizer),
#                                max_new_tokens=15,
#                                context_size=BASE_CONFIG["context_length"]
#                                )
# print(token_ids_to_text(token_ids,tokenizer))
