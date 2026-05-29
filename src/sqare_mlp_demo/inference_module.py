# Copyright (c) 2026 laolin. See LICENSE for details.

import torch
import numpy as np
from train_module import SquareMLP  # 复用模型结构
from data_utils import DataManager  # 复用数据处理逻辑

class Predictor:
    def __init__(self, model_path,x_min,x_max):
        self.dm = DataManager(x_min=x_min, x_max=x_max)
        self.model = SquareMLP()
        # 加载保存的权重
        model_fn="square_model.pth"
        self.model.load_state_dict(torch.load(f"{model_path}/{model_fn}"))
        self.model.eval()

    def predict(self, x_value):
        """
        输入一个或多个数字，返回 y = x^2 的预测值
        """
        # 转换为数组处理
        x_input = np.array(x_value, dtype=np.float32).reshape(-1, 1)
        
        # 数据预处理
        x_norm = self.dm.normalize_x(x_input)
        x_tensor = torch.FloatTensor(x_norm)
        
        # 模型推理
        with torch.no_grad():
            y_norm = self.model(x_tensor).numpy()
            
        # 结果还原
        y_pred = self.dm.denormalize_y(y_norm)
        return y_pred

# --- 使用示例 ---
if __name__ == "__main__":
    x_min,x_max=-20,50
    save_path = "dist-data"
    
    predictor = Predictor(save_path,x_min,x_max)
    
    # 测试一些数值
    test_cases = [-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20, 50]
    predictions = predictor.predict(test_cases)
    
    print("\n--- 推理结果 ---")
    for x, y_p in zip(test_cases, predictions):
        y_real = x**2
        error = abs(y_real - y_p[0])
        error_rate = f"{(error/y_real*100):.4f}%" if y_real != 0 else "N/A"
        print(f"x: {x:<6} | 预测: {y_p[0]:>12.2f} | 真实: {y_real:>12} | 误差: {error:.2f} | 误差率: {error_rate}")
