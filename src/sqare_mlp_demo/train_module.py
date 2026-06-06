# Copyright (c) 2026 laolin. See LICENSE for details.

import os
import torch
import torch.nn as nn
import torch.optim as optim

# --- 共用模型定义 ---
class SquareMLP(nn.Module):
    def __init__(self):
        super(SquareMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x)

def train_model(epochs, model_path, x_min, x_max):
    from data_utils import DataManager
    
    # 1. 准备数据
    dm = DataManager(x_min=x_min, x_max=x_max)
    x_train, y_train = dm.generate_data(n_samples=20000)
    
    # 2. 初始化模型
    model = SquareMLP()  # 模型
    criterion = nn.MSELoss() # Loss 函数
    optimizer = optim.Adam(model.parameters(), lr=0.001)  # 优化器
    
    # 3. 训练循环
    print("开始训练...")
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(x_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 500 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.8f}")

    # 4. 保存模型权重
    model_fn = "square_model.pth"
    torch.save(model.state_dict(), f"{model_path}/{model_fn}")
    print(f"模型已保存为 {model_path}/{model_fn}")

if __name__ == "__main__":
    epochs=5000
    x_min,x_max=-20,50
    model_path = "dist-data"

    if not os.path.exists(model_path): # 如果文件夹不存在，则创建一个
        os.makedirs(model_path)
    train_model(epochs=epochs, model_path=model_path, x_min=x_min, x_max=x_max)
