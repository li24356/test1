import numpy as np
import scipy.ndimage
import scipy.signal
import os

# ===============================
# 1. 全局配置
# ===============================
SHAPE = (128, 128, 128)  # (nz, nx, ny) 深度, Inline, Crossline
NUM_SAMPLES = 220        # 生成样本数量
START_INDEX = 200        # 文件名起始编号

# 路径配置
ROOT_DIR = "fault_seg_dataset2"
SEISMIC_DIR = os.path.join(ROOT_DIR, "seismic")
LABEL_DIR = os.path.join(ROOT_DIR, "label")

# 创建目录
os.makedirs(SEISMIC_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)

# ===============================
# 2. 辅助函数：雷克子波
# ===============================
def ricker_wavelet(freq, dt=0.004, length=0.100):
    t = np.arange(-length/2, length/2, dt)
    y = (1.0 - 2.0*(np.pi**2)*(freq**2)*(t**2)) * np.exp(-(np.pi**2)*(freq**2)*(t**2))
    return y

# ===============================
# 3. 核心生成逻辑
# ===============================
def generate_synthetic_pair(shape=(128, 128, 128)):
    nz, nx, ny = shape
    
    # --------------------------------------------------
    # Step 1: 生成水平层状反射系数 (修正版)
    # --------------------------------------------------
    # 基础随机场
    reflectivity = np.random.normal(0, 1.0, size=shape).astype(np.float32)
    
    # 【关键修正】 sigma=(1.0, 10.0, 10.0)
    # Z轴(1.0): 弱平滑，保留高频反射层
    # XY轴(10.0): 强平滑，模拟广阔的水平沉积地层
    reflectivity = scipy.ndimage.gaussian_filter(reflectivity, sigma=(1.0, 10.0, 10.0))
    
    # 增强对比度
    reflectivity = (reflectivity - reflectivity.mean()) / (reflectivity.std() + 1e-8)

    # --------------------------------------------------
    # Step 2: 初始化位移场 (X, Y, Z 三个方向)
    # --------------------------------------------------
    # 我们需要分别记录三个方向的位移
    shift_z = np.zeros(shape, dtype=np.float32)
    shift_x = np.zeros(shape, dtype=np.float32)
    shift_y = np.zeros(shape, dtype=np.float32)
    
    # 生成基础网格坐标
    Z3, X3, Y3 = np.meshgrid(np.arange(nz), np.arange(nx), np.arange(ny), indexing="ij")

    # --------------------------------------------------
    # Step 3: 添加背景褶皱 (Folding)
    # --------------------------------------------------
    # 为了简化，背景褶皱主要影响 Z 轴（地层起伏）
    fold_field = np.zeros((nx, ny), dtype=np.float32)
    num_folds = np.random.randint(2, 5)
    
    for _ in range(num_folds):
        # 随机高斯包
        bk = np.random.uniform(-10, 10)       # 幅度
        ck = np.random.uniform(0, nx)         # x中心
        dk = np.random.uniform(0, ny)         # y中心
        sigma = np.random.uniform(20, 50)     # 宽度
        
        # 二维高斯函数
        term = ((X3[0,:,:] - ck)**2 + (Y3[0,:,:] - dk)**2) / (2 * sigma**2)
        fold_field += bk * np.exp(-term)
        
    # 将褶皱应用到 Z 位移场，随深度增加影响可能变大
    for z in range(nz):
        factor = 1.0 + 0.5 * (z / nz) # 深度越深，构造越复杂一点
        shift_z[z, :, :] += fold_field * factor

    # 添加简单的平面倾斜 (Planar Shear)
    e0 = np.random.uniform(-3, 3)
    f = np.random.uniform(-0.05, 0.05)
    g = np.random.uniform(-0.05, 0.05)
    plane_trend = e0 + f*X3 + g*Y3
    shift_z += plane_trend

    # --------------------------------------------------
    # Step 4: 添加断层 (Faulting) - 包含走滑和倾向滑移
    # --------------------------------------------------
    fault_label = np.zeros(shape, dtype=np.float32)
    num_faults = np.random.randint(2, 6) # 随机断层数量
    
    for _ in range(num_faults):
        # --- 4.1 随机定义断层几何参数 ---
        px, py, pz = np.random.uniform(20, nx-20), np.random.uniform(20, ny-20), np.random.uniform(20, nz-20)
        strike = np.radians(np.random.uniform(0, 360))
        
        # 决定断层类型
        # 30% 概率生成走滑断层 (Strike-slip)，70% 生成倾向滑移断层 (Dip-slip)
        is_strike_slip = np.random.rand() < 0.3
        
        if is_strike_slip:
            # 走滑断层通常非常陡，接近 90 度
            dip = np.radians(np.random.uniform(80, 90))
        else:
            # 正/逆断层倾角通常在 60-80 度之间
            dip = np.radians(np.random.uniform(50, 80))
            
        # 计算法向量
        nnx = np.sin(dip) * np.cos(strike)
        nny = np.sin(dip) * np.sin(strike)
        nnz = np.cos(dip)
        
        # 计算每个体素到断层面的距离
        dist_plane = nnx*(X3 - px) + nny*(Y3 - py) + nnz*(Z3 - pz)
        
        # --- 4.2 计算位移量 (Displacement Magnitude) ---
        max_disp = np.random.uniform(4, 12) # 最大错动像素数
        
        # 随距离断层中心的距离衰减 (让断层有范围，不是无限延伸)
        dist_center = np.sqrt((X3-px)**2 + (Y3-py)**2 + (Z3-pz)**2)
        radius = np.random.uniform(30, 60)
        
        # 错动量分布
        disp_mag = max_disp * np.exp(-(dist_center**2) / (2 * radius**2))
        
        # --- 4.3 分解位移向量 (Vector Decomposition) ---
        # 仅在断层一侧 (dist_plane > 0) 施加位移
        mask_side = dist_plane > 0
        
        if is_strike_slip:
            # [走滑断层]: 沿走向 (Strike) 移动
            # 位移分量在 X 和 Y 轴
            dx = disp_mag * np.cos(strike)
            dy = disp_mag * np.sin(strike)
            
            shift_x[mask_side] += dx[mask_side]
            shift_y[mask_side] += dy[mask_side]
            # shift_z 不变 (或加极少量微动)
        else:
            # [倾向滑移断层]: 主要是上下错动
            # 简化模型：主要加在 Z 轴 (垂直剪切模型)
            shift_z[mask_side] += disp_mag[mask_side]
            
        # --- 4.4 生成标签 ---
        # 标记条件：1. 距离断层面很近  2. 该位置确实发生了错动
        fault_thickness = 1.2 # 标签半径 (总厚度约 2.4 像素)
        mask_fault = (np.abs(dist_plane) <= fault_thickness) & (disp_mag > 0.5)
        fault_label[mask_fault] = 1.0

    # --------------------------------------------------
    # Step 5: 应用 3D 变形 (Warping)
    # --------------------------------------------------
    # 构建变形后的坐标场
    # map_coordinates 需要的坐标顺序是 (Axis0_coords, Axis1_coords, Axis2_coords)
    # 即 (Z_new, X_new, Y_new)
    coords = np.array([
        Z3 + shift_z,
        X3 + shift_x,
        Y3 + shift_y
    ])
    
    # 使用最近邻插值或线性插值映射反射系数
    # order=1 (线性) 比较平衡，mode='nearest' 处理边界
    warped_reflectivity = scipy.ndimage.map_coordinates(
        reflectivity, coords, order=1, mode='nearest'
    )

    # --------------------------------------------------
    # Step 6: 卷积与后处理
    # --------------------------------------------------
    # 卷积雷克子波 (只沿 Z 轴卷积)
    peak_freq = np.random.uniform(25, 35)
    wavelet = ricker_wavelet(peak_freq)
    seismic = scipy.ndimage.convolve1d(warped_reflectivity, wavelet, axis=0)
    
    # 添加随机噪声
    noise_level = np.random.uniform(0.05, 0.15)
    noise = np.random.normal(0, 1, size=shape) * np.std(seismic) * noise_level
    seismic_final = seismic + noise
    
    # 全局标准化 (Mean=0, Std=1)
    seismic_final = (seismic_final - np.mean(seismic_final)) / (np.std(seismic_final) + 1e-8)
    
    return seismic_final.astype(np.float32), fault_label.astype(np.float32)

# ===============================
# 4. 主执行函数
# ===============================
def main():
    print(f"==================================================")
    print(f"开始生成合成地震数据")
    print(f"尺寸: {SHAPE}")
    print(f"数量: {NUM_SAMPLES}")
    print(f"起始编号: {START_INDEX}")
    print(f"保存位置: {ROOT_DIR}")
    print(f"==================================================")
    
    for i in range(NUM_SAMPLES):
        idx = START_INDEX + i
        
        # 生成数据对
        seismic, label = generate_synthetic_pair(SHAPE)
        
        # 构建文件路径
        seismic_path = os.path.join(SEISMIC_DIR, f"{idx}.dat")
        label_path = os.path.join(LABEL_DIR, f"{idx}.dat")
        
        # 保存为 Raw Binary
        seismic.tofile(seismic_path)
        label.tofile(label_path)
        
        # 进度打印
        if (i + 1) % 10 == 0:
            print(f"[进度] 已完成 {i + 1}/{NUM_SAMPLES} -> {idx}.dat")

    print("\n所有数据生成完毕！")

if __name__ == "__main__":
    main()
