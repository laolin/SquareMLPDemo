# Copyright (c) 2026 laolin. See LICENSE for details.

import os, sys
import torch
import numpy as np
from train_module_v2 import SquareMLP_v2  # 模型结构V2
from data_utils import DataManager  # 复用数据处理逻辑

import matplotlib.pyplot as plt # 导入绘图库


class Predictor:
    def __init__(self, config):
        dim=config['dim']
        x_min,x_max = config['x_min'],config['x_max']
        activation=config['activation']
        model_path=config['model_path']        

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dm = DataManager( x_min, x_max)
        self.model = SquareMLP_v2(hidden_size=dim,activation=activation).to(self.device)

        # 加载保存的权重        
        file_path = os.path.join(model_path, f"square_model_{dim}_{x_min}_{x_max}_{activation}.pth")
        print(f"加载模型权重: {file_path}")
        self.model.load_state_dict(torch.load(file_path, map_location=self.device))
        self.model.eval()

    def predict(self, x_value):
        """ 输入一个或多个数字，返回 y = x^2 的预测值 """
        # 转换为数组处理
        x_input = np.array(x_value, dtype=np.float32).reshape(-1, 1)
        
        # 数据预处理
        x_norm = self.dm.normalize_x(x_input)
        x_tensor = torch.FloatTensor(x_norm).to(self.device)
        
        # 模型推理
        with torch.no_grad():
            y_norm_tensor = self.model(x_tensor)
            # 将结果搬回 CPU 才能转换为 numpy
            y_norm = y_norm_tensor.cpu().numpy()
            
        # 结果还原
        y_pred = self.dm.denormalize_y(y_norm)
        return y_pred

    def plot_results(self):
        """ 绘制从 2*min 到 2*max 的对比曲线 """
        # 1. 确定绘图范围
        plot_x_min = self.dm.x_min * 2
        plot_x_max = self.dm.x_max * 2
        
        # 2. 生成密集的测试点以绘制平滑曲线
        x_plot = np.linspace(plot_x_min, plot_x_max, 1000).reshape(-1, 1)
        y_pred = self.predict(x_plot)
        y_real = x_plot ** 2
        
        # 3. 开始绘图
        plt.figure(figsize=(12, 7))
        plt.plot(x_plot, y_real, 'g--', label='Real y = x^2', alpha=0.7)
        plt.plot(x_plot, y_pred, 'r-', label='MLP Prediction', linewidth=2)
        
        # 绘制训练边界（标注出模型见识过的范围）
        plt.axvline(x=self.dm.x_min, color='blue', linestyle=':', label='Train Boundary')
        plt.axvline(x=self.dm.x_max, color='blue', linestyle=':')
        
        # 4. 图表修饰
        plt.title(f"MLP Extrapolation Test: Range [{plot_x_min}, {plot_x_max}]")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.grid(True, which='both', linestyle='--', alpha=0.5)
        plt.legend()
        
        # 重点：标注内插和外推区域
        plt.text((self.dm.x_min + self.dm.x_max)/2, plot_x_max**2 * 0.1, 
                 "Interpolation Zone\n(High Accuracy)", ha='center', color='blue')
        plt.text(plot_x_max * 0.7, plot_x_max**2 * 0.5, 
                 "Extrapolation Zone\n(Linear Failure)", ha='center', color='red')
        
        plt.show()


# --- 使用示例 ---
if __name__ == "__main__":
    save_path = "dist-data"
    config={
        "model_path": save_path,
        "dim":512,  # 为了简便，我们规定，dim一定要4的倍数。因为在函数里面我们有一个 /4 的运算。
        "x_min":-5000,
        "x_max":10000,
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

    predictor = Predictor(config)
    
    # 1. 测试一些基础线性分布点
    base_points = np.linspace(x_min, x_max, 20)

    # 2. 增加特殊值
    special_points = np.array([
        0,              # 极值点/顶点（测试模型在底部的平滑度）
        -0.5, 0.5,      # 零点附近的微小值（测试分辨率）
        1.0, -1.0,      # 单位值
        x_min, x_max,   # 严格的训练边界
        x_min - 5,      # 左侧外推点（测试超出训练范围的表现）
        x_max + 50,     # 右侧外推点（测试超出训练范围的表现）
        x_max * 1.1,    # 远距离外推点
        x_max * 1.2,    # 远距离外推点
        x_max * 1.3,    # 远距离外推点
        x_max * 1.4,    # 远距离外推点
        x_max * 1.5,    # 远距离外推点
        x_min * 1.1,    # 远距离外推点
        x_min * 1.2,    # 远距离外推点
        x_min * 1.3,    # 远距离外推点
        x_min * 1.4,    # 远距离外推点
        x_min * 1.5,    # 远距离外推点
        -5, 5           # 对称性测试（测试模型是否理解偶函数特性）
    ])

    # 3. 合并、去重并排序（排序后打印结果更容易观察规律）
    test_cases = np.unique(np.concatenate([special_points,base_points ])).reshape(-1, 1)
    
    # 执行推理
    predictions = predictor.predict(test_cases)
    
    print(f"\n--- 增强测试结果 (训练范围: [{x_min}, {x_max}]) ---")
    print(f"{'x':>10} | {'预测值 y_pred':>15} | {'真实值 y_real':>15} | {'误差率':>10}")
    print("-" * 65)
    for x, y_p in zip(test_cases.flatten(), predictions.flatten()):
        y_real = x**2
        error = abs(y_real - y_p)
        # 处理 y_real 为 0 的情况防止报错
        error_rate = f"{(error/y_real*100):.4f}%" if y_real != 0 else "N/A"
        
        # 标记出外推点（超出训练范围的点）
        tag = "[外推]" if x < x_min or x > x_max else ""
        print(f"{x:10.2f} | {y_p:15.2f} | {y_real:15.2f} | {error_rate:>10} {tag}")

    # 执行绘图功能
    print("\n正在生成可视化图表...")
    predictor.plot_results()
