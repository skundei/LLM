import os
import sys
import torch
from pathlib import Path
cur_dir=os.path.dirname(os.path.abspath(__file__)) # 获取脚本的绝对路径后得到脚本的目录
cur_dir=Path(cur_dir)
parent_dir=str(cur_dir.parent)
sys.path.append(parent_dir) # 添加文件的查找路径
# for path in sys.path:
#     print(path)
from model import GPTModel
from gpt_download import download_and_load_gpt2
from param import load_weights_into_gpt
from download_data import format_input,val_data,train_loader,val_loader,test_loader,test_data

BASE_CONFIG={
    "vocab_size":50257,
    "context_length":1024,
    "drop_rate":0.0,
    "qkv_bias":True
}
model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
CHOOSE_MODEL="gpt2-medium (355M)"
BASE_CONFIG.update(model_configs[CHOOSE_MODEL])
model_size=CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")
settings,params=download_and_load_gpt2(model_size=model_size,models_dir="gpt2")
model=GPTModel(BASE_CONFIG)
load_weights_into_gpt(model,params=params)
model.eval()
torch.manual_seed(123)
input_text=format_input(val_data[0])
print(input_text)
import tiktoken # 分词器
tokenizer=tiktoken.get_encoding("gpt2")



# from generate_text import generate,text_to_token_ids,token_ids_to_text
# token_ids=generate(model=model,
#                    idx=text_to_token_ids(input_text,tokenizer),
#                    max_new_tokens=35,
#                    context_size=BASE_CONFIG["context_length"],
#                    eos_id=50256)
# generated_text=token_ids_to_text(token_ids,tokenizer)
# response_text=generated_text[len(input_text):].strip()
# print(response_text)
from train import calc_loss_loader,train_model_simple
from generate_text import generate,text_to_token_ids,token_ids_to_text,generate_text_simple
device="cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
# torch.manual_seed(123)
# with torch.no_grad():
#     train_loss=calc_loss_loader(train_loader,model,device,num_batches=5)
#     val_loss=calc_loss_loader(val_loader,model,device,num_batches=5)
# print(train_loss)
# print(val_loss)

# 微调部分 模型训练
# import time
# start_time=time.time()
# torch.manual_seed(123)
# optimizer=torch.optim.AdamW(model.parameters(),lr=0.00005,weight_decay=0.1)
# num_epches=2
# train_losses,val_losses,tokens_seen=train_model_simple(model,train_loader,val_loader,optimizer,device,num_epochs=num_epches
#                                                        ,eval_freq=5,eval_iter=5,start_context=format_input(val_data[0]),
#                                                        tokenizer=tokenizer)
# end_time=time.time()
# excution_time_minutes=(end_time-start_time)/60
# print(f"excution_time:{excution_time_minutes}")

# 保存模型
import re
file_name=f"{re.sub(r'[ ()]','',CHOOSE_MODEL) }-sft.pth"
file_path=cur_dir/file_name
# torch.save(model.state_dict(),file_path)
# print(f"Model saved as {file_name}")
# 加载训练好的模型
model=GPTModel(BASE_CONFIG)   
model.load_state_dict(torch.load(file_path))
model.to(device)
model.eval()
# 画图部分
# from train import plot_losses
# epochs_tensor=torch.linspace(0,num_epches,len(train_losses))
# plot_losses(epochs_tensor,tokens_seen,train_losses,val_losses)

torch.manual_seed(123)
for entry in test_data[:3]:
    input_text = format_input(entry)
    token_ids=generate(model,idx=text_to_token_ids(input_text,tokenizer).to(device),
                       max_new_tokens=256,
                       context_size=BASE_CONFIG["context_length"],
                       eos_id=50256)
    generated_text=token_ids_to_text(token_ids,tokenizer)
    response_text=(generated_text[len(input_text):].replace("### Response:","").strip())
    print(input_text)
    print(f"\nCorrect response:\n>> {entry['output']}")
    print(f"\nModel response:\n>> {response_text.strip()}")
    print("------------------------------------------------")


from tqdm import tqdm
import json
save_path=cur_dir/"instruction-data-with-response.json"
for i,entry in tqdm(enumerate(test_data),total=len(test_data)):
    input_text=format_input(entry)

    token_ids=generate(model=model,
                       idx=text_to_token_ids(input_text,tokenizer).to(device),
                       max_new_tokens=256,
                       context_size=BASE_CONFIG["context_length"],
                       eos_id=50256)   # 这个函数有结束词元，遇到了结束词源就会停止生成
    generated_text=token_ids_to_text(token_ids,tokenizer)
    response_text=(generated_text[len(input_text):].replace("### Response:","").strip())
    test_data[i]["model_response"]=response_text
with open(save_path,"w") as file:
    json.dump(test_data,file,indent=4)




