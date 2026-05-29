# Copyright (c) 2026 laolin. See LICENSE for details.

import os, sys
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim

# --- 共用模型定义 ---
class SquareMLP_v2(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, output_size=1,activation="SiLU"):
        super(SquareMLP_v2, self).__init__()
        act_fn = nn.SiLU() if activation == "SiLU" else nn.ReLU()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size//4),
            act_fn,
            nn.Linear(hidden_size//4, hidden_size),
            act_fn,
            nn.Linear(hidden_size, hidden_size//4),
            act_fn,
            nn.Linear(hidden_size//4, output_size),
        )
    def forward(self, x):
        return self.net(x)

def train_model(config):

    dim=config['dim']
    x_min,x_max = config['x_min'],config['x_max']

    epochs=config['epochs']
    n_samples=config['n_samples']
    batch_size=config['batch_size']
    learning_rate=config['learning_rate']
    activation=config['activation']
    model_path=config['model_path']    

    # 检测 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前训练设备: {device}")
    from data_utils import DataManager
    
    # 1. 准备数据
    dm = DataManager(x_min,x_max)
    x_train, y_train = dm.generate_data(n_samples=n_samples)
    # 将数据搬移到 GPU
    x_train = x_train.to(device)
    y_train = y_train.to(device)

    # 2. 初始化模型
    model = SquareMLP_v2(hidden_size=dim,activation=activation).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    steps_per_epoch = math.ceil(n_samples / batch_size)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer,max_lr=learning_rate,epochs=epochs,steps_per_epoch=steps_per_epoch)
 
    # 3. 训练循环
    for epoch in range(epochs):
        model.train()
        # 代替 DataLoader 的极速方案
        indices = torch.randperm(n_samples, device=device)
        x_shuffled = x_train[indices]
        y_shuffled = y_train[indices]
        epoch_loss = 0
        for i in range(0, n_samples, batch_size):
            batch_x = x_shuffled[i : i + batch_size]
            batch_y = y_shuffled[i : i + batch_size]
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            scheduler.step()

        avg_loss = epoch_loss *batch_size/ n_samples
        
        if 1 or epoch % 10 == 0:
            lr=optimizer.param_groups[0]['lr']
            print(time.strftime("[%H:%M:%S]"),f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.5g}, lr: {lr:.5g}")
            
    # 4. 保存模型权重
    file_path = os.path.join(model_path, f"square_model_{dim}_{x_min}_{x_max}_{activation}.pth")
    torch.save(model.state_dict(), file_path)
    print(f"模型已成功保存至: {file_path}")

if __name__ == "__main__":
    save_path = "dist-data"
    if not os.path.exists(save_path): # 如果文件夹不存在，则创建一个
        os.makedirs(save_path)

    t0=time.time()
    config={
        "model_path": save_path,
        "dim":512,  # 为了简便，我们规定，dim一定要4的倍数。因为在函数里面我们有一个 /4 的运算。
        "x_min":-5000,
        "x_max":10000,
        "epochs":10,
        "n_samples":10*1000*1000,
        "batch_size":20*1000,
        "learning_rate":0.001,
        "activation":"SiLU", # "SiLU" 或 "ReLU"
    }
    
    if len(sys.argv) >= 2:  # 检查是否有足够参数
        try:
            dim = int(sys.argv[1])
            if dim > 64 and dim%4==0:
                config['dim']=dim
        except:
            pass
    if len(sys.argv) >= 4:  # 检查是否有足够参数
        try:
            x_min = int(sys.argv[2])
            x_max = int(sys.argv[3])
            if x_min < x_max:
                config['x_min']=x_min
                config['x_max']=x_max
        except:
            pass            
    if len(sys.argv) >= 5:  # 检查是否有足够参数
        activation = sys.argv[4]
        if activation in ["SiLU","ReLU"]:
            config['activation']=activation

    print(f"开始训练 dim:{config['dim']} mix:{config['x_min']} max:{config['x_max']}",
          f"epochs:{config['epochs']} n_samples:{config['n_samples']:,}, batch_size:{config['batch_size']:,}")
    train_model(config)
    seconds = time.time() - t0
    print(f"训练耗时: {seconds:.1f}秒")
