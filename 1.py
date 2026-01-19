import numpy as np
import scipy.ndimage
import os

# ===============================
# 基本配置
# ===============================
SHAPE = (128, 128, 128)  # (nz, nx, ny)
NUM_SAMPLES = 220

ROOT_DIR = "fault_seg_dataset"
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
    # 1. 3D 反射率模型（关键修改 ①）
    # --------------------------------------------------
    reflectivity = np.random.normal(0, 0.3, size=shape).astype(np.float32)

    # 沿 z 方向平滑，形成层状结构
    reflectivity = scipy.ndimage.gaussian_filter(reflectivity, sigma=(2.5, 0.5, 0.5))

    # --------------------------------------------------
    # 2. Folding + Planar shear（与你原代码一致）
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
    # 3. Faulting（关键修改 ② + ③）
    # --------------------------------------------------
    fault_label = np.zeros(shape, dtype=np.float32)

    Z3, X3, Y3 = np.meshgrid(
        np.arange(nz),
        np.arange(nx),
        np.arange(ny),
        indexing="ij"
    )

    num_faults = np.random.randint(3, 7)

    for _ in range(num_faults):
        # 随机断层中心
        px, py, pz = np.random.uniform(20, nx-20), np.random.uniform(20, ny-20), np.random.uniform(20, nz-20)

        strike = np.radians(np.random.uniform(0, 360))
        dip = np.radians(np.random.uniform(60, 85))

        # 法向量
        nx_f = np.sin(dip) * np.cos(strike)
        ny_f = np.sin(dip) * np.sin(strike)
        nz_f = np.cos(dip)

        dist_plane = nx_f*(X3-px) + ny_f*(Y3-py) + nz_f*(Z3-pz)

        # 位移大小
        max_disp = np.random.uniform(5, 15)
        disp = max_disp * np.exp(-(dist_plane**2)/(2*30**2))

        # 位移方向：沿断层倾向（水平投影）
        dx = nx_f * disp
        dy = ny_f * disp

        mask = dist_plane > 0
        total_shift[mask] += disp[mask]

        # 标签：距离断层面 ≤ 1 voxel（关键修改 ③）
        fault_label[np.abs(dist_plane) <= 1.0] = 1.0

    # --------------------------------------------------
    # 4. 应用位移（3D 插值）
    # --------------------------------------------------
    coords = np.array([
        Z3 + total_shift,
        X3,
        Y3
    ])

    seismic = scipy.ndimage.map_coordinates(
        reflectivity,
        coords,
        order=1,
        mode="nearest"
    )

    # --------------------------------------------------
    # 5. Ricker 子波卷积
    # --------------------------------------------------
    wavelet = ricker_wavelet(np.random.uniform(20, 35))
    seismic = scipy.ndimage.convolve1d(seismic, wavelet, axis=0)

    # --------------------------------------------------
    # 6. 加噪声 + 标准化
    # --------------------------------------------------
    noise = np.random.normal(0, 0.08*np.std(seismic), size=shape)
    seismic = seismic + noise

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
