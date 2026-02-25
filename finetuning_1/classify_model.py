import sys
import os
from pathlib import Path
cur_dir=os.path.dirname(os.path.abspath(__file__)) # 获取脚本的绝对路径后得到脚本的目录
cur_dir=Path(cur_dir)
parent_dir=str(cur_dir.parent)
print(parent_dir)
sys.path.append(parent_dir) # 添加文件的查找路径
from model import GPTModel
from config import GPT_CONFIG_124M,model_configs
import torch
import torch.nn as nn
device="cuda" if torch.cuda.is_available() else "cpu"
GPT_CONFIG_124M.update(model_configs["gpt2-small (124M)"])
# print(GPT_CONFIG_124M)
model=GPTModel(GPT_CONFIG_124M)
model.load_state_dict(torch.load("model.pth"))
model.eval()  # dropout层已经被禁用 batchnormal层开始使用平均参数,这个模型没有使用batchnormal层
# print(model.drop_emb.training)
for param in model.parameters():  # 取消梯度更新
    param.requires_grad=False
torch.manual_seed(123)  # 让分类头这里的参数进行固定
model.out_head=nn.Linear(GPT_CONFIG_124M["emb_dim"],2)
for param in model.trf_blocks[-1].parameters():
    param.requires_grad=True
for param in model.final_norm.parameters():
    param.requires_grad=True
model.to(device)   # 跟张量不一样这里是就地修改模型

import tiktoken # 分词器
tokenizer=tiktoken.get_encoding("gpt2")
# inputs = tokenizer.encode("Do you have time")
# inputs = torch.tensor(inputs).unsqueeze(0)
# print(inputs)
# print(inputs.shape)
# with torch.no_grad():
#     outputs=model(inputs)
# print(model.out_head.weight.requires_grad)
# print(outputs)
# print(outputs.shape)
# print(outputs[:,-1,:])

def calc_accuracy_loader(data_loader,model:GPTModel,device,num_batches=None):
    """这个函数计算模型的准确率"""
    model.eval()
    correct_predictions,num_examples=0,0

    if num_batches==None:  # batch的数量  ,这个地方可能仅仅使用少部分的batch来计算准确率
        num_batches=len(data_loader)
    else:
        num_batches=min(num_batches,len(data_loader))
    for i,(input_batch,target_batch) in enumerate(data_loader):
        if i<num_batches:
            input_batch=input_batch.to(device)   # 这个地方不是修改原来的张量，而是返回一个新的张量，新的张量位于指定的设备上
            target_batch=target_batch.to(device)
            with torch.no_grad():
                logits=model(input_batch)[:,-1,:]
            predicted_labels=torch.argmax(logits,dim=-1)
            num_examples += predicted_labels.shape[0]
            correct_predictions+=(
                (predicted_labels==target_batch).sum().item()
            )
        else:
            break
    return correct_predictions/num_examples

def calc_loss_batch(input_batch,target_batch,model,device):
    """计算一个batch的损失"""
    input_batch=input_batch.to(device)
    target_batch=target_batch.to(device)
    logits=model(input_batch)[:,-1,:]
    loss=nn.functional.cross_entropy(logits,target_batch)
    return loss

def calc_loss_loader(data_loader,model,device,num_batches=None):
    total_loss=0
    if len(data_loader)==0:
        return float("nan")
    elif num_batches is None:
        num_batches=len(data_loader)
    else:
        num_batches=min(len(data_loader),num_batches)
    for i ,(input_batch,target_batch) in enumerate(data_loader):
        if i<num_batches:
            loss=calc_loss_batch(input_batch,target_batch,model,device)
            total_loss +=loss.item()
        else:
            break
    return total_loss/num_batches

# 模型训练
def train_classifier_simple(model,train_loader,val_loader,optimizer,device,num_epochs,eval_freq,eval_iter):
    train_losses,val_losses,train_accs,val_accs=[],[],[],[]
    example_seen,global_step=0,-1
    for epoch in range(num_epochs):
        model.train()
        for input_batch,target_batch in train_loader:
            optimizer.zero_grad()
            loss=calc_loss_batch(input_batch,target_batch,model,device)
            loss.backward()
            optimizer.step()
            example_seen +=input_batch.shape[0]
            global_step+=1

            if global_step%eval_freq==0:  # 计算损失值
                train_loss,val_loss=evaluate_model(model,train_loader,val_loader,device,eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}):"
                      f"Train loss {train_loss:.3f},"
                      f"Val loss {val_loss:.3f}"
                      )

        train_accuracy=calc_accuracy_loader(train_loader,model,device,num_batches=eval_iter) # 计算准确率
        val_accuracy=calc_accuracy_loader(val_loader,model,device,num_batches=eval_iter)
        print(f"Training accuracy: {train_accuracy*100:.2f}% |",end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)
    return train_losses,val_losses,train_accs,val_accs,example_seen


def evaluate_model(model,train_loader,val_loader,device,eval_iter):
    model.eval()   # 需要进入评估模式,因为求损失值的函数都是在训练模式下进行求解的
    with torch.no_grad():
        train_loss=calc_loss_loader(train_loader,model,device,num_batches=eval_iter)   # 小批量评估
        val_loss=calc_loss_loader(val_loader,model,device,num_batches=eval_iter)
    model.train()
    return train_loss,val_loss
# 模型训练
import time
from download_data import train_loader,val_loader,test_loader
start_time=time.time()
optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=0.1)  # weight_decay参数用于实现权重衰减（L2正则化）
num_epochs=5
train_losses,val_losses,train_accs,val_accs,example_seen =train_classifier_simple(model,train_loader,val_loader,optimizer,
                                                                                  device,num_epochs,eval_freq=50,eval_iter=5)
end_time=time.time()
execution_time_minutes=(end_time-start_time) /60
print(f"Training completed in {execution_time_minutes:.2f} minutes.")

import matplotlib.pyplot as plt
def plot_values(epochs_seen,example_seen,train_values,val_values,label="loss"):
    fig,ax1=plt.subplots(figsize=(5,3))
    ax1.plot(epochs_seen,train_values,label=f"Train {label}")
    ax1.plot(epochs_seen,val_values,linestyle="-.",label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())  # 将字符串的第一个字母变成大写，其余字母变为小写
    ax1.legend()

    ax2=ax1.twiny()  # 在当前坐标轴（ax1）的上方创建一个新的 X 轴（共享同一个 Y 轴），从而实现双 X 轴的效果。
    ax2.plot(example_seen,train_values,alpha=0)
    ax2.set_xlabel("Example seen")

    fig.tight_layout()
    save_file=cur_dir/f"{label}-plot.pdf"
    plt.savefig(save_file)
    plt.show()



epochs_tensor = torch.linspace(0,num_epochs,len(train_losses))
example_seen_tensor=torch.linspace(0,example_seen,len(train_losses))
plot_values(epochs_tensor,example_seen_tensor,train_losses,val_losses)

epochs_tensor=torch.linspace(0,num_epochs,len(train_accs))
example_seen_tensor=torch.linspace(0,example_seen,len(train_accs))
plot_values(epochs_tensor,example_seen_tensor,train_accs,val_accs,label="accuracy")


train_accuracy = calc_accuracy_loader(train_loader, model, device)
val_accuracy = calc_accuracy_loader(val_loader, model, device)
test_accuracy = calc_accuracy_loader(test_loader, model, device)
print(f"Training accuracy: {train_accuracy*100:.2f}%")
print(f"Validation accuracy: {val_accuracy*100:.2f}%")
print(f"Test accuracy: {test_accuracy*100:.2f}%")

def classify_review(text,model:GPTModel,tokenizer,device,max_length=None,pad_token_id=50256):
    model.eval()
    input_ids=tokenizer.encode(text)
    supported_context_length=model.pos_emb.weight.shape[0]
    input_ids=input_ids[:min(max_length,supported_context_length)]
    input_ids += [pad_token_id]* (max_length-len(input_ids))

    input_tensor=torch.tensor(input_ids,device=device).unsqueeze(0)
    with torch.no_grad():
        logits=model(input_tensor)[:,-1,:]
    predicted_label=torch.argmax(logits,dim=-1).item()
    return "spam" if predicted_label==1 else "not spam"

text_1 = (
    "You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award."
)
from download_data import train_dataset
print(classify_review(
    text_1, model, tokenizer, device, max_length=train_dataset.max_length
))
save_path=cur_dir/"review_classifier.pth"
torch.save(model.state_dict(),save_path)