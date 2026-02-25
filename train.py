import torch
from data import creat_dataloader_v1
from config import GPT_CONFIG_124M
from model import GPTModel
from generate_text import generate_text_simple,text_to_token_ids,token_ids_to_text
import tiktoken
torch.manual_seed(123)

file_path="the-verdict.txt"
with open(file_path,"r",encoding="utf-8") as file:
    text_data=file.read()
train_ratio=0.90
split_idx=int(train_ratio*len(text_data))
train_data=text_data[:split_idx]
val_data=text_data[split_idx:]

# 训练集
train_loader=creat_dataloader_v1(
    txt=train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_works=0
)
# 验证集
val_loader=creat_dataloader_v1(
    txt=val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_works=0
)

def calc_loss_batch(input_batch,target_batch,model,device):   # 计算一个batch中的交叉熵损失
    input_batch=input_batch.to(device)
    target_batch=target_batch.to(device)
    logits=model(input_batch)
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),target_batch.flatten(0,1))
    return loss

def calc_loss_loader(data_loader,model,device,num_batches=None):
    total_loss=0.
    if len(data_loader)==0:
        return float("nan")
    elif num_batches is None:
        num_batches=len(data_loader)
    else:
        num_batches=min(num_batches,len(data_loader))    # 可能是自己选择的一部分batch的数量
    for i,(input_batch,target_batch) in enumerate(data_loader):
        if i<num_batches:
            loss=calc_loss_batch(input_batch,target_batch,model,device)
            total_loss+=loss.item()
        else:
            break
    return total_loss/num_batches

def train_model_simple(model,train_loader,val_loader,
                       optimizer,device,num_epochs,
                       eval_freq,eval_iter,start_context,tokenizer):
    train_losses,val_losses,track_tokens_seen=[],[],[]
    tokens_seen,global_step=0,-1
    for epoch in range(num_epochs):
        model.train()
        for input_batch,target_batch in train_loader:
            optimizer.zero_grad()
            loss=calc_loss_batch(input_batch,target_batch,model,device)
            loss.backward()
            optimizer.step()
            tokens_seen+=input_batch.numel()  # 统计训练过程中已经处理过的 token 的总数量。
            global_step+=1  # 权重更新次数

            if global_step%eval_freq==0:    # 可选的评估步骤, 这个判断是控制评估的频率
                train_loss,val_loss=evaluate_model(
                    model,train_loader,val_loader,device,eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}):"
                      f"Train loss {train_loss:.3f},"
                      f"Val loss {val_loss:.3f}"
                      )

        generate_and_print_sample(model,tokenizer,device,start_context)
    return train_losses,val_losses,track_tokens_seen

def evaluate_model(model,train_loader,val_loader,device,eval_iter):  # 对模型进行评估
    model.eval()
    with torch.no_grad():
        train_loss=calc_loss_loader(train_loader,model,device,num_batches=eval_iter)
    val_loss=calc_loss_loader(val_loader,model,device,num_batches=eval_iter)
    model.train()
    return train_loss,val_loss

def generate_and_print_sample(model,tokenizer,device,start_context):  # 生成简单的样例
    model.eval()
    context_size=model.pos_emb.weight.shape[0]
    encoded=text_to_token_ids(start_context,tokenizer).to(device)
    with torch.no_grad():
        token_ids=generate_text_simple(model=model,idx=encoded,max_new_tokens=50,context_size=context_size)
    decoded_text=token_ids_to_text(token_ids,tokenizer)
    print(decoded_text.replace("\n"," "))
    model.train()

# device="cuda" if torch.cuda.is_available() else "cpu"
# model=GPTModel(GPT_CONFIG_124M)
# model.to(device)
# tokenizer=tiktoken.get_encoding("gpt2")
# torch.manual_seed(123)
# optimizer=torch.optim.AdamW(model.parameters(),lr=0.0004,weight_decay=0.1)
# num_epochs=10
# train_losses,val_losses,tokens_seen=train_model_simple(model,train_loader,val_loader,optimizer,device,
#                                                        num_epochs,eval_freq=5,eval_iter=5,
#                                                        start_context="Every effort moves you",tokenizer=tokenizer)


# device="cuda" if torch.cuda.is_available() else "cpu"
# model=GPTModel(GPT_CONFIG_124M)
# model.to(device)
# with torch.no_grad():
#     train_loss=calc_loss_loader(train_loader,model,device)
#     val_loss=calc_loss_loader(val_loader,model,device)
# print("Training loss:",train_loss)
# print("Validation loss:",val_loss)

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
def plot_losses(epochs_seen,tokens_seen,train_losses,val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")    # 图例放在右上角
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))  # x 轴只显示整数刻度

    
    ax2 = ax1.twiny()  # 创建一个共享 y 轴的新 x 轴
    ax2.plot(tokens_seen, train_losses, alpha=0)  # 透明曲线，仅用于对齐刻度
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()  # 自动调整子图间距，防止标签重叠
    plt.savefig("loss-plot.pdf")
    plt.show()

# epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
# plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
def main():
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=GPTModel(GPT_CONFIG_124M)
    model.to(device)
    tokenizer=tiktoken.get_encoding("gpt2")
    torch.manual_seed(123)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0004,weight_decay=0.1)
    num_epochs=10
    train_losses,val_losses,tokens_seen=train_model_simple(model,train_loader,val_loader,optimizer,device,
                                                        num_epochs,eval_freq=5,eval_iter=5,
                                                        start_context="Every effort moves you",tokenizer=tokenizer)


    # with torch.no_grad():
    #     train_loss=calc_loss_loader(train_loader,model,device)
    #     val_loss=calc_loss_loader(val_loader,model,device)
    # print("Training loss:",train_loss)
    # print("Validation loss:",val_loss)


if __name__=="main":
    main()

