import numpy as np
import scipy.ndimage
import os
import argparse

# ===============================
# 1. 全局配置（可被 CLI 覆盖）
# ===============================
SHAPE = (128, 128, 128)   # (nz, nx, ny)
NUM_SAMPLES = 220
START_INDEX = 200
ROOT_DIR = "fault_seg_dataset3"

# 先进设置
DOUBLE_SIDED = True       # 双侧错动更真实
INTERP_MODE = "reflect"   # 边界插值：reflect 更自然
ADAPTIVE_LABEL = True     # 标签阈值与断层强度自适应
SEED = None               # 设为整数以复现，如 42

# ===============================
# 2. 雷克子波
# ===============================
def ricker_wavelet(freq, dt=0.004, length=0.100):
    t = np.arange(-length/2, length/2, dt, dtype=np.float32)
    y = (1.0 - 2.0*(np.pi**2)*(freq**2)*(t**2)) * np.exp(-(np.pi**2)*(freq**2)*(t**2))
    return y.astype(np.float32)

# ===============================
# 3. 生成一对数据
# ===============================
def generate_synthetic_pair(shape=(128, 128, 128), double_sided=True, interp_mode="reflect", adaptive_label=True):
    nz, nx, ny = shape

    # 反射率：XY 强平滑、Z 保留高频
    reflectivity = np.random.normal(0, 1.0, size=shape).astype(np.float32)
    reflectivity = scipy.ndimage.gaussian_filter(reflectivity, sigma=(1.0, 10.0, 10.0))
    reflectivity = (reflectivity - reflectivity.mean()) / (reflectivity.std() + 1e-8)

    # 位移场
    shift_z = np.zeros(shape, dtype=np.float32)
    shift_x = np.zeros(shape, dtype=np.float32)
    shift_y = np.zeros(shape, dtype=np.float32)

    # 网格
    Z3, X3, Y3 = np.meshgrid(np.arange(nz), np.arange(nx), np.arange(ny), indexing="ij")

    # 背景褶皱（主要作用 Z）
    fold_field = np.zeros((nx, ny), dtype=np.float32)
    num_folds = np.random.randint(2, 5)
    for _ in range(num_folds):
        bk = np.random.uniform(-10, 10)
        ck = np.random.uniform(0, nx)
        dk = np.random.uniform(0, ny)
        sigma = np.random.uniform(20, 50)
        term = ((X3[0, :, :] - ck)**2 + (Y3[0, :, :] - dk)**2) / (2 * sigma**2)
        fold_field += bk * np.exp(-term)

    for z in range(nz):
        factor = 1.0 + 0.5 * (z / nz)
        shift_z[z, :, :] += fold_field * factor

    # 平面剪切趋势
    e0 = np.random.uniform(-3, 3)
    f = np.random.uniform(-0.05, 0.05)
    g = np.random.uniform(-0.05, 0.05)
    plane_trend = e0 + f*X3 + g*Y3
    shift_z += plane_trend.astype(np.float32)

    # 断层
    fault_label = np.zeros(shape, dtype=np.float32)
    num_faults = np.random.randint(2, 6)

    for _ in range(num_faults):
        px = np.random.uniform(20, nx-20)
        py = np.random.uniform(20, ny-20)
        pz = np.random.uniform(20, nz-20)
        strike = np.radians(np.random.uniform(0, 360))

        is_strike_slip = np.random.rand() < 0.3
        dip = np.radians(np.random.uniform(80, 90) if is_strike_slip else np.random.uniform(50, 80))

        nnx = np.sin(dip) * np.cos(strike)
        nny = np.sin(dip) * np.sin(strike)
        nnz = np.cos(dip)

        dist_plane = nnx*(X3 - px) + nny*(Y3 - py) + nnz*(Z3 - pz)

        max_disp = np.random.uniform(4, 12)
        dist_center = np.sqrt((X3-px)**2 + (Y3-py)**2 + (Z3-pz)**2)
        radius = np.random.uniform(30, 60)
        disp_mag = (max_disp * np.exp(-(dist_center**2) / (2 * radius**2))).astype(np.float32)

        mask_pos = dist_plane > 0
        mask_neg = dist_plane < 0

        if is_strike_slip:
            # 走滑：沿走向方向的水平位移（保持 cos/sin 定义）
            dx = (disp_mag * np.cos(strike)).astype(np.float32)
            dy = (disp_mag * np.sin(strike)).astype(np.float32)
            if double_sided:
                shift_x[mask_pos] += dx[mask_pos]
                shift_y[mask_pos] += dy[mask_pos]
                shift_x[mask_neg] -= dx[mask_neg]
                shift_y[mask_neg] -= dy[mask_neg]
            else:
                shift_x[mask_pos] += dx[mask_pos]
                shift_y[mask_pos] += dy[mask_pos]
        else:
            # 倾向滑移：主要 Z 方向上下错动
            if double_sided:
                shift_z[mask_pos] += disp_mag[mask_pos]
                shift_z[mask_neg] -= disp_mag[mask_neg]
            else:
                shift_z[mask_pos] += disp_mag[mask_pos]

        # 标签：几何+强度阈值
        fault_thickness = 1.2
        strength_thr = (0.3 * max_disp) if adaptive_label else 0.5
        mask_fault = (np.abs(dist_plane) <= fault_thickness) & (disp_mag > strength_thr)
        fault_label[mask_fault] = 1.0

    # 3D 变形插值（float32 降内存）
    coords = np.array([Z3 + shift_z, X3 + shift_x, Y3 + shift_y], dtype=np.float32)
    warped_reflectivity = scipy.ndimage.map_coordinates(reflectivity, coords, order=1, mode=interp_mode)

    # 子波卷积（沿 Z）
    peak_freq = np.random.uniform(25, 35)
    wavelet = ricker_wavelet(peak_freq)
    seismic = scipy.ndimage.convolve1d(warped_reflectivity, wavelet, axis=0)
    seismic = seismic.astype(np.float32)

    # 噪声 + 标准化
    noise_level = np.random.uniform(0.05, 0.15)
    seismic_std = np.std(seismic).astype(np.float32) + 1e-8
    noise = (np.random.normal(0, 1, size=shape).astype(np.float32)) * seismic_std * noise_level
    seismic_final = seismic + noise
    seismic_final = (seismic_final - np.mean(seismic_final)) / (np.std(seismic_final) + 1e-8)

    return seismic_final.astype(np.float32), fault_label.astype(np.float32)

# ===============================
# 4. 主程序
# ===============================
def main():
    parser = argparse.ArgumentParser(description="Generate synthetic 3D seismic + fault labels")
    parser.add_argument("--root_dir", type=str, default=ROOT_DIR)
    parser.add_argument("--samples", type=int, default=NUM_SAMPLES)
    parser.add_argument("--start", type=int, default=START_INDEX)
    parser.add_argument("--seed", type=int, default=SEED if SEED is not None else None)
    parser.add_argument("--double_sided", action="store_true" if not DOUBLE_SIDED else "store_false",
                        help=("toggle: default True" if DOUBLE_SIDED else "toggle: default False"))
    parser.add_argument("--interp_mode", type=str, default=INTERP_MODE, choices=["nearest", "reflect", "mirror", "wrap"])
    args = parser.parse_args()

    root_dir = args.root_dir
    seismic_dir = os.path.join(root_dir, "seismic")
    label_dir = os.path.join(root_dir, "label")
    os.makedirs(seismic_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    if args.seed is not None:
        np.random.seed(args.seed)

    print("==================================================")
    print(f"开始生成合成地震数据")
    print(f"尺寸: {SHAPE}")
    print(f"数量: {args.samples}")
    print(f"起始编号: {args.start}")
    print(f"保存位置: {root_dir}")
    print(f"双侧错动: {True if DOUBLE_SIDED else False if args.double_sided else True}")
    print(f"边界插值: {args.interp_mode}")
    print("==================================================")

    for i in range(args.samples):
        idx = args.start + i
        seismic, label = generate_synthetic_pair(
            SHAPE,
            double_sided=(DOUBLE_SIDED if not args.double_sided else not DOUBLE_SIDED),
            interp_mode=args.interp_mode,
            adaptive_label=ADAPTIVE_LABEL
        )
        seismic_path = os.path.join(seismic_dir, f"{idx}.dat")
        label_path = os.path.join(label_dir, f"{idx}.dat")
        seismic.tofile(seismic_path)
        label.tofile(label_path)

        if (i + 1) % 10 == 0:
            print(f"[进度] 已完成 {i + 1}/{args.samples} -> {idx}.dat")

    print("\n所有数据生成完毕！")

if __name__ == "__main__":
    main()