import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import json
from Dataset import load_datasets
from model import ConvLSTM_UNet
import os


def plot_predictions(
    x, y_true, y_pred, params, save_path="prediction_visualization.png"
):
    """
    可视化输入、真实标签和模型预测。
    x: (T_in, C, H, W)
    y_true: (T_out, 1, H, W)
    y_pred: (T_out, 1, H, W)
    """
    # 将 Tensor 转换为 numpy 数组，并移动到 CPU
    x = x.cpu().numpy()
    y_true = y_true.cpu().numpy()
    y_pred = y_pred.cpu().numpy()

    # 预测步长由 y_true 的形状决定
    prediction_steps = y_true.shape[0]

    # --- Bug 修复 2: 修正输入降水通道的索引 ---
    # 根据 Dataset.py, 输入 x 的通道拼接顺序是: era5_variables, past_precip, coords
    # 我们要可视化的是 past_precip, 它的索引就是 era5_variables 的数量。
    precip_channel_idx = len(params["era5_variables"])
    input_precip_last_frame = x[-1, precip_channel_idx, :, :]

    # 设置子图
    num_cols = prediction_steps
    # 如果没有预测步数（例如 y_true 为空），则不绘图
    if num_cols == 0:
        print("Warning: No prediction steps to visualize.")
        return

    fig, axes = plt.subplots(3, num_cols, figsize=(num_cols * 3.5, 9))
    # 如果只有一个预测步，axes 不是二维数组，需要处理
    if num_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    # 定义颜色映射和范围。注意：你的数据是标准化的，范围可能不是[0,1]
    # 为了对比，我们使用 y_true 和 y_pred 的共同范围
    vmin = min(y_true.min(), y_pred.min())
    vmax = max(y_true.max(), y_pred.max())
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = "jet"

    for i in range(num_cols):
        # 1. 绘制输入 (只绘制最后一帧输入作为参考)
        ax = axes[0, i]
        if i == 0:
            # 输入数据的范围可能也不同，单独标准化
            input_norm = colors.Normalize(
                vmin=input_precip_last_frame.min(), vmax=input_precip_last_frame.max()
            )
            ax.imshow(input_precip_last_frame, cmap=cmap, norm=input_norm)
            ax.set_title(f"Input Precip (t=-1)")
        ax.axis("off")

        # 2. 绘制真实值
        ax = axes[1, i]
        im = ax.imshow(y_true[i, 0, :, :], cmap=cmap, norm=norm)
        ax.set_title(f"True (t=+{i+1})")
        ax.axis("off")

        # 3. 绘制预测值
        ax = axes[2, i]
        im = ax.imshow(y_pred[i, 0, :, :], cmap=cmap, norm=norm)
        ax.set_title(f"Pred (t=+{i+1})")
        ax.axis("off")

    fig.colorbar(
        im, ax=axes.ravel().tolist(), orientation="vertical", fraction=0.02, pad=0.04
    )
    fig.suptitle("Precipitation Forecast Visualization (Normalized Scale)", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    print(f"Saving visualization to {save_path}")
    plt.savefig(save_path, dpi=150)
    plt.close()


def main(params):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prediction_steps = int(
        (params["prediction_window_hours"] * 60) / params["time_resolution_minutes"]
    )

    print("Loading test dataset for visualization...")
    # --- Bug 修复 1: 修正 load_datasets 的调用方式 ---
    # batch_size=1, shuffle=False 以便稳定地获取一个样本
    params_vis = params.copy()
    params_vis["batch_size"] = 1
    params_vis["num_workers"] = 0  # 可视化时设为0

    try:
        _, _, test_loader = load_datasets(params_vis)
    except StopIteration:
        print("Error: Test loader is empty. Cannot get a sample.")
        return

    # 初始化模型
    model = ConvLSTM_UNet(
        in_ch=params["in_channels"],
        out_ch=1,
        base_ch=params["base_ch"],
        out_steps=prediction_steps,
    ).to(device)

    # 加载训练好的模型权重
    model_path = params["model_save_path"]
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at '{model_path}'")
        return

    print(f"Loading model from {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 获取一个测试样本
    try:
        with torch.no_grad():
            x_sample, y_true_sample = next(iter(test_loader))
            x_sample, y_true_sample = x_sample.to(device), y_true_sample.to(device)

            # 进行预测
            y_pred_sample = model(x_sample)
    except StopIteration:
        print("Error: Test loader is empty. Cannot get a sample.")
        return

    # 从批次中取出第一个样本进行绘图
    # (B, T, C, H, W) -> (T, C, H, W)
    x_single = x_sample[0]
    y_true_single = y_true_sample[0]
    y_pred_single = y_pred_sample[0]

    # 调用绘图函数
    plot_predictions(
        x_single,
        y_true_single,
        y_pred_single,
        params,
        save_path="prediction_visualization.png",
    )


if __name__ == "__main__":
    PARAMS_PATH = "params.json"
    try:
        with open(PARAMS_PATH) as f:
            params = json.load(f)
    except FileNotFoundError:
        print(f"错误: 找不到配置文件 '{PARAMS_PATH}'。")
        exit()
    except json.JSONDecodeError:
        print(f"错误: 配置文件 '{PARAMS_PATH}' 格式不正确。")
        exit()

    main(params)
