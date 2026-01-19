import numpy as np
import matplotlib.pyplot as plt
import os

# --- 配置参数 ---
# 必须与生成时的参数一致
SHAPE = (128, 128, 128)  # (nz, nx, ny) -> (深度, Inline, Crossline)
DATA_DIR = "fault_seg_dataset"
SEISMIC_DIR = os.path.join(DATA_DIR, "seismic")
LABEL_DIR = os.path.join(DATA_DIR, "label")

def load_dat_file(filepath, shape):
    """
    读取 .dat (Raw Binary) 文件并重塑形状
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到文件: {filepath}")
        
    # 读取 float32 二进制数据
    data = np.fromfile(filepath, dtype=np.float32)
    
    # 检查数据大小是否匹配
    expected_size = np.prod(shape)
    if data.size != expected_size:
        raise ValueError(f"文件大小不匹配! 期望 {expected_size} 个点, 实际读取 {data.size} 个点。请检查 SHAPE 设置。")
        
    # 重塑为 3D 数组
    return data.reshape(shape)

def visualize_ortho_slices(seismic, label, slice_indices=None, file_idx=0):
    """
    可视化三个正交切片：
    1. Time Slice (水平切片, Z轴固定)
    2. Inline Slice (垂直切片, X轴固定)
    3. Crossline Slice (垂直切片, Y轴固定)
    """
    nz, nx, ny = seismic.shape
    
    # 如果没指定切片位置，默认取中心
    if slice_indices is None:
        z_idx, x_idx, y_idx = nz // 2, nx // 2, ny // 2
    else:
        z_idx, x_idx, y_idx = slice_indices

    # 创建画布
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Sample Index: {file_idx} (Shape: {seismic.shape})", fontsize=16)

    # --- 辅助函数：绘制单个切片 ---
    def plot_slice(ax, bg_data, fg_data, title, xlabel, ylabel):
        # 绘制地震背景 (灰度图)
        # vmin/vmax 用于调整对比度，通常取标准差的倍数
        std = np.std(bg_data)
        ax.imshow(bg_data, cmap='gray', vmin=-3*std, vmax=3*std, aspect='auto')
        
        # 绘制断层标签 (叠加红色，透明度处理)
        # 创建一个 mask，只有标签为 1 的地方才显示颜色
        mask = np.ma.masked_where(fg_data < 0.5, fg_data)
        ax.imshow(mask, cmap='jet_r', interpolation='nearest', alpha=0.6, aspect='auto')
        
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    # -----------------------------------------------------------
    # 第一行：纯地震数据
    # -----------------------------------------------------------
    
    # 1. Z-slice (深度切片 / Time Slice)
    # 取 data[z, :, :] -> 形状 (nx, ny)
    ax = axes[0, 0]
    ax.imshow(seismic[z_idx, :, :], cmap='gray', aspect='auto')
    ax.set_title(f"Z Slice (Depth={z_idx})")
    ax.set_xlabel("Crossline (y)")
    ax.set_ylabel("Inline (x)")

    # 2. X-slice (Inline Profile)
    # 取 data[:, x, :] -> 形状 (nz, ny). 通常地震剖面 Z 轴向下
    ax = axes[0, 1]
    ax.imshow(seismic[:, x_idx, :], cmap='gray', aspect='auto')
    ax.set_title(f"X Slice (Inline={x_idx})")
    ax.set_xlabel("Crossline (y)")
    ax.set_ylabel("Depth (z)")

    # 3. Y-slice (Crossline Profile)
    # 取 data[:, :, y] -> 形状 (nz, nx)
    ax = axes[0, 2]
    ax.imshow(seismic[:, :, y_idx], cmap='gray', aspect='auto')
    ax.set_title(f"Y Slice (Crossline={y_idx})")
    ax.set_xlabel("Inline (x)")
    ax.set_ylabel("Depth (z)")

    # -----------------------------------------------------------
    # 第二行：地震数据 + 断层标签叠加
    # -----------------------------------------------------------
    
    # 1. Z-slice Overlay
    plot_slice(axes[1, 0], seismic[z_idx, :, :], label[z_idx, :, :], 
               "Overlay Z (Depth)", "Crossline (y)", "Inline (x)")

    # 2. X-slice Overlay
    plot_slice(axes[1, 1], seismic[:, x_idx, :], label[:, x_idx, :], 
               "Overlay X (Inline)", "Crossline (y)", "Depth (z)")

    # 3. Y-slice Overlay
    plot_slice(axes[1, 2], seismic[:, :, y_idx], label[:, :, y_idx], 
               "Overlay Y (Crossline)", "Inline (x)", "Depth (z)")

    plt.tight_layout()
    plt.show()

def main():
    # 要读取的文件编号 (根据你的生成代码，从 200 开始)
    TARGET_INDEX = 207
    
    seismic_path = os.path.join(SEISMIC_DIR, f"{TARGET_INDEX}.dat")
    label_path = os.path.join(LABEL_DIR, f"{TARGET_INDEX}.dat")
    
    try:
        print(f"正在读取文件: {TARGET_INDEX} ...")
        
        # 1. 读取数据
        vol_seismic = load_dat_file(seismic_path, SHAPE)
        vol_label = load_dat_file(label_path, SHAPE)
        
        print(f"数据读取成功。")
        print(f"地震数据范围: Min={vol_seismic.min():.2f}, Max={vol_seismic.max():.2f}")
        print(f"标签包含值: {np.unique(vol_label)}") # 应该只有 0.0 和 1.0
        
        # 2. 可视化
        # 切片位置：默认中心，也可以手动指定如 (64, 64, 64)
        # 你可以修改这里的值来查看不同位置的切片
        slices = (64, 64, 64) 
        
        visualize_ortho_slices(vol_seismic, vol_label, slice_indices=slices, file_idx=TARGET_INDEX)
        
    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == "__main__":
    main()
