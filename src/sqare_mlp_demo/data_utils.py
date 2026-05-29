# Copyright (c) 2026 laolin. See LICENSE for details.

import torch
import numpy as np

class DataManager:
    def __init__(self, x_min, x_max):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = 0
        self.y_max = x_max**2

    def generate_data(self, n_samples=20000):
        # 生成原始数据
        x_raw = np.linspace(self.x_min, self.x_max, n_samples).reshape(-1, 1)
        y_raw = x_raw**2
        
        # 归一化到 [0, 1]
        x_norm = (x_raw - self.x_min) / (self.x_max - self.x_min)
        y_norm = (y_raw - self.y_min) / (self.y_max - self.y_min)
        
        return torch.FloatTensor(x_norm), torch.FloatTensor(y_norm)

    def normalize_x(self, x):
        return (x - self.x_min) / (self.x_max - self.x_min)

    def denormalize_y(self, y_norm):
        return y_norm * (self.y_max - self.y_min) + self.y_min
