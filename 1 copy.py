import numpy as np
import scipy.ndimage
import os

# ===============================
# 基本配置
# ===============================
SHAPE = (128, 128, 128)  # (nz, nx, ny)
NUM_SAMPLES = 220

ROOT_DIR = "fault_seg_dataset1"
SEISMIC_DIR = os.path.join(ROOT_DIR, "seismic")
LABEL_DIR = os.path.join(ROOT_DIR, "label")

os.makedirs(SEISMIC_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)


# ===============================
# Ricker 子波
# ===============================
def ricker_wavelet(freq, dt=0.004, length=0.100):
    t = np.arange(-length/2, length/2, dt)
    y = (1.0 - 2.0*(np.pi**2)*(freq**2)*(t**2)) * np.exp(-(np.pi**2)*(freq**2)*(t**2))
    return y


# ===============================
# 核心：生成一对数据
# ===============================
def generate_synthetic_pair(shape=(128, 128, 128)):
    nz, nx, ny = shape
    
    # --------------------------------------------------
    # 1. 3D 反射率模型 (修正版)
    # --------------------------------------------------
    # 原始随机噪声
    reflectivity = np.random.normal(0, 1.0, size=shape).astype(np.float32)
    
    # 【关键修改】: 
    # sigma=(1.0, 10.0, 10.0) 
    # Z轴(1.0): 保留较丰富的高频变化，模拟不同层位。
    # XY轴(10.0): 强平滑，模拟地层的横向连续性。
    reflectivity = scipy.ndimage.gaussian_filter(reflectivity, sigma=(1.0, 10.0, 10.0))
    
    # 稍微增强一下对比度，防止平滑后数值太平
    reflectivity = (reflectivity - reflectivity.mean()) / (reflectivity.std() + 1e-8)

    # --------------------------------------------------
    # 2. Folding + Planar shear (保持不变)
    # --------------------------------------------------
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    total_shift = np.zeros(shape, dtype=np.float32)

    # Gaussian folding
    s1 = np.zeros((nx, ny), dtype=np.float32)
    for _ in range(np.random.randint(2, 5)):
        bk = np.random.uniform(-10, 10)
        ck = np.random.uniform(0, nx)
        dk = np.random.uniform(0, ny)
        sigma = np.random.uniform(20, 50)
        s1 += bk * np.exp(-((X-ck)**2 + (Y-dk)**2)/(2*sigma**2))
    
    # 这里加一个 Z 轴的随机缩放，增加非线性
    for z in range(nz):
        total_shift[z] += s1 * (1.5 * z / nz)

    # Planar shear
    e0 = np.random.uniform(-3, 3)
    f = np.random.uniform(-0.05, 0.05)
    g = np.random.uniform(-0.05, 0.05)
    s2 = e0 + f*X + g*Y
    for z in range(nz):
        total_shift[z] += s2

    # --------------------------------------------------
    # 3. Faulting (修正标签逻辑)
    # --------------------------------------------------
    fault_label = np.zeros(shape, dtype=np.float32)
    Z3, X3, Y3 = np.meshgrid(
        np.arange(nz), np.arange(nx), np.arange(ny), indexing="ij"
    )
    
    num_faults = np.random.randint(3, 7)
    
    for _ in range(num_faults):
        px, py, pz = np.random.uniform(20, nx-20), np.random.uniform(20, ny-20), np.random.uniform(20, nz-20)
        strike = np.radians(np.random.uniform(0, 360))
        dip = np.radians(np.random.uniform(60, 85))
        
        nx_f = np.sin(dip) * np.cos(strike)
        ny_f = np.sin(dip) * np.sin(strike)
        nz_f = np.cos(dip)
        
        dist_plane = nx_f*(X3-px) + ny_f*(Y3-py) + nz_f*(Z3-pz)
        
        # 位移计算
        max_disp = np.random.uniform(5, 15)
        # 衰减半径
        decay_radius = 30
        disp = max_disp * np.exp(-(dist_plane**2)/(2*decay_radius**2))
        
        # 另外增加一个距离中心的衰减，让断层有“尽头”
        dist_center = np.sqrt((X3-px)**2 + (Y3-py)**2 + (Z3-pz)**2)
        spatial_decay = np.exp(-(dist_center**2)/(2*(decay_radius*1.5)**2))
        
        final_disp = disp * spatial_decay
        
        # 应用位移
        mask_side = dist_plane > 0
        total_shift[mask_side] += final_disp[mask_side]
        
        # 【关键修改】: 标签生成
        # 1. 几何距离近 (dist_plane <= 1.0)
        # 2. 且 实际错动量足够大 (final_disp > 0.5)
        # 这样避免了在断层尖灭处（没有错动的地方）打标签
        mask_fault = (np.abs(dist_plane) <= 1.2) & (final_disp > 0.5)
        fault_label[mask_fault] = 1.0

    # --------------------------------------------------
    # 4. 应用位移 (3D 插值) - 保持不变
    # --------------------------------------------------
    # 注意：这里我们只改变了 Z 轴的采样坐标，这意味着我们模拟的是“垂直剪切”
    # 这在地震合成中是可以接受的简化。
    coords = np.array([
        Z3 + total_shift, # 只有 Z 坐标被扭曲了
        X3,
        Y3
    ])
    
    # 边界模式建议用 nearest 或 reflect，避免边缘出现大片 0
    seismic = scipy.ndimage.map_coordinates(
        reflectivity, coords, order=1, mode="nearest"
    )

    # --------------------------------------------------
    # 5. Ricker 子波卷积 - 保持不变
    # --------------------------------------------------
    peak_freq = np.random.uniform(20, 35)
    wavelet = ricker_wavelet(peak_freq)
    seismic = scipy.ndimage.convolve1d(seismic, wavelet, axis=0)

    # --------------------------------------------------
    # 6. 加噪声 + 标准化 - 保持不变
    # --------------------------------------------------
    noise = np.random.normal(0, 1, size=shape)
    # 根据信号强度调整噪声比例
    seismic_std = np.std(seismic)
    seismic = seismic + noise * (0.05 * seismic_std) # 略微降低噪声，0.3有点太大了
    
    seismic = (seismic - seismic.mean()) / (seismic.std() + 1e-6)
    
    return seismic.astype(np.float32), fault_label.astype(np.float32)


# ===============================
# 主程序：保存为 .dat
# ===============================
def main():
    print(f"开始生成 {NUM_SAMPLES} 个样本")

    for i in range(NUM_SAMPLES):
        seismic, label = generate_synthetic_pair(SHAPE)

        seismic.tofile(os.path.join(SEISMIC_DIR, f"{i+200}.dat"))
        label.tofile(os.path.join(LABEL_DIR, f"{i+200}.dat"))

        if (i+1) % 10 == 0:
            print(f"  已完成 {i+1}/{NUM_SAMPLES}")

    print("数据生成完成！")


if __name__ == "__main__":
    main()
