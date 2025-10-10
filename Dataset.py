import torch
from torch.utils.data import Dataset, DataLoader
import xarray as xr
import numpy as np
import os
import random


class Era5ZarrDataset(Dataset):
    def __init__(self, zarr_path, params):
        """
        适用于由 preproc_era5.py 生成的单个连续 Zarr 存储的数据集。

        Args:
            zarr_path (str): 到 Zarr 存储的路径 (e.g., "path/to/processed_data/train")。
            params (dict): 从 params.json 加载的配置字典。
        """
        super().__init__()

        if not os.path.exists(zarr_path):
            raise FileNotFoundError(f"Zarr store not found at: {zarr_path}")

        print(f"Loading dataset from single Zarr store: {zarr_path}...")

        # 使用 xarray 打开 Zarr 存储。`decode_times=False` 可以加快打开速度。
        self.ds = xr.open_zarr(zarr_path, decode_times=False)

        # 从配置中获取参数
        self.input_steps = params["input_steps"]
        self.patch_size = params["patch_size"]
        self.input_variables = params["era5_variables"]

        # 计算预测步数
        self.prediction_steps = int(
            (params["prediction_window_hours"] * 60) / params["time_resolution_minutes"]
        )

        # 总样本长度 = 输入步数 + 预测步数
        self.total_steps = self.input_steps + self.prediction_steps

        # 数据集的总时间长度
        self.time_len = self.ds.dims["time"]

        # 获取空间维度
        self.H = self.ds.dims["latitude"]
        self.W = self.ds.dims["longitude"]

        # 检查空间尺寸是否足够大以进行裁剪
        if self.H < self.patch_size or self.W < self.patch_size:
            raise ValueError(
                f"Dataset dimensions ({self.H}x{self.W}) are smaller than patch_size ({self.patch_size})."
            )

        # 计算坐标网格，并将其转换为 torch tensor 以便高效拼接
        lon_grid, lat_grid = np.meshgrid(
            self.ds.longitude.values, self.ds.latitude.values
        )
        # 将坐标标准化到 [-1, 1] 范围，这是一种常见的做法，有助于模型学习
        lat_grid_norm = (lat_grid - lat_grid.mean()) / (lat_grid.std() + 1e-6)
        lon_grid_norm = (lon_grid - lon_grid.mean()) / (lon_grid.std() + 1e-6)

        # 堆叠成 (2, H, W) 的形状
        coords_grid = np.stack([lat_grid_norm, lon_grid_norm], axis=0)
        self.coords_tensor = torch.from_numpy(coords_grid).float()

        print("Dataset loaded successfully.")
        print(f"  -> Total time steps: {self.time_len}")
        print(
            f"  -> Input steps: {self.input_steps}, Prediction steps: {self.prediction_steps}"
        )
        print(f"  -> Number of available samples: {self.__len__()}")

    def __len__(self):
        """
        可生成的样本总数。
        """
        return self.time_len - self.total_steps + 1

    def __getitem__(self, idx):
        """
        根据索引 idx 获取一个样本。
        """
        # 1. 确定时间切片
        start_t = idx
        input_end_t = start_t + self.input_steps
        target_end_t = input_end_t + self.prediction_steps

        # 2. 随机裁剪一个 patch 的起始位置
        h_start = random.randint(0, self.H - self.patch_size)
        w_start = random.randint(0, self.W - self.patch_size)

        # 定义空间切片
        lat_slice = slice(h_start, h_start + self.patch_size)
        lon_slice = slice(w_start, w_start + self.patch_size)

        # 3. 读取输入数据
        # 使用 xarray 的 isel 高效读取数据子集
        input_data_slice = self.ds[self.input_variables].isel(
            time=slice(start_t, input_end_t), latitude=lat_slice, longitude=lon_slice
        )

        # 读取过去的降水数据
        past_precip_slice = self.ds["precip_rate_log"].isel(
            time=slice(start_t, input_end_t), latitude=lat_slice, longitude=lon_slice
        )

        # 将 xarray DataArray 转换为 numpy 数组
        input_features = (
            input_data_slice.to_array().values
        )  # Shape: (F, T, H_patch, W_patch)
        input_features = np.transpose(
            input_features, (1, 0, 2, 3)
        )  # Shape: (T, F, H_patch, W_patch)

        past_precip = past_precip_slice.values[
            :, np.newaxis, :, :
        ]  # Shape: (T, 1, H_patch, W_patch)

        # 4. 获取坐标 patch
        # 从预先计算的坐标张量中裁剪
        coords_patch = self.coords_tensor[:, lat_slice, lon_slice]
        # 扩展时间维度以匹配输入
        coords_patch_seq = coords_patch.unsqueeze(0).repeat(
            self.input_steps, 1, 1, 1
        )  # Shape: (T, 2, H_patch, W_patch)

        # 5. 组装输入 X
        # 将所有输入特征在通道维度上拼接
        x_data_np = np.concatenate(
            [input_features, past_precip], axis=1
        )  # (T, F+1, H_patch, W_patch)
        x_tensor = torch.from_numpy(x_data_np).float()

        # 拼接坐标张量
        x = torch.cat(
            [x_tensor, coords_patch_seq], dim=1
        )  # Final shape: (T, F+1+2, H_patch, W_patch)

        # 6. 读取并组装目标 Y
        target_slice = self.ds["precip_rate_log"].isel(
            time=slice(input_end_t, target_end_t),
            latitude=lat_slice,
            longitude=lon_slice,
        )
        y_raw = target_slice.values  # Shape: (T_out, H_patch, W_patch)

        # 增加通道维度
        y = (
            torch.from_numpy(y_raw).float().unsqueeze(1)
        )  # Shape: (T_out, 1, H_patch, W_patch)

        return x, y


def load_datasets(params):
    """
    用于加载训练、验证和测试数据集的辅助函数。
    """
    processed_dir = params["processed_data_dir"]

    # 构建到 Zarr 存储的路径
    train_path = os.path.join(processed_dir, "train")
    val_path = os.path.join(processed_dir, "val")
    test_path = os.path.join(processed_dir, "test")

    # 创建数据集实例
    train_ds = Era5ZarrDataset(train_path, params)
    val_ds = Era5ZarrDataset(val_path, params)
    test_ds = Era5ZarrDataset(test_path, params)

    # 创建数据加载器
    train_loader = DataLoader(
        train_ds,
        batch_size=params["batch_size"],
        shuffle=True,
        num_workers=params["num_workers"],
        pin_memory=True,  # 推荐在GPU训练时开启
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=params["batch_size"],
        shuffle=False,
        num_workers=params["num_workers"],
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=params["batch_size"],
        shuffle=False,
        num_workers=params["num_workers"],
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
