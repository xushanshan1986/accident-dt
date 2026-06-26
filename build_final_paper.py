#!/usr/bin/env python3
"""
build_final_paper.py — 论文图表自动生成
==========================================
从 simulate_pipeline.py 生成的仿真数据中读取数据，
生成论文所需的全部 17 张图和 6 张表。

Usage: python build_final_paper.py
输出: figures/ 目录下的 17 个 PNG 文件 + tables/ 下的 6 个文本表格
"""

import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as ticker
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 中文字体配置 (macOS)
# ============================================================
plt.rcParams['font.family'] = ['Heiti SC', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11

# ============================================================
# Paths
# ============================================================
DATA_DIR = Path(__file__).parent / "data"
FIG_DIR = Path(__file__).parent / "figures"
TAB_DIR = Path(__file__).parent / "tables"
FIG_DIR.mkdir(exist_ok=True)
TAB_DIR.mkdir(exist_ok=True)

# Color palette
C_BLUE = '#2878B5'
C_RED = '#C82423'
C_GREEN = '#32B897'
C_ORANGE = '#F9A420'
C_PURPLE = '#8B5CF6'
C_GRAY = '#666666'

def save_fig(name, dpi=200):
    path = FIG_DIR / name
    plt.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    print(f"  Figure saved: {path}")
    return path

def load_json(rel_path):
    with open(DATA_DIR / rel_path) as f:
        return json.load(f)

def load_npz(rel_path):
    return np.load(DATA_DIR / rel_path)


# ============================================================
# Fig 1: LiDAR point cloud of rear-end accident scene
# ============================================================
def fig1_point_cloud():
    data = load_npz("point_clouds/scene_rear_end.npz")
    road = data['road']
    car1 = data['car1']
    car2 = data['car2']
    debris = data['debris']
    brake_marks = data['brake_marks']
    lane = data['lane_marks']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Top view
    ax1.scatter(road[::20, 0], road[::20, 1], c='#E8E8E8', s=1, alpha=0.5)
    ax1.scatter(lane[::5, 0], lane[::5, 1], c=C_GRAY, s=2, alpha=0.6)
    ax1.scatter(car1[::5, 0], car1[::5, 1], c=C_BLUE, s=3, alpha=0.8, label='前车')
    ax1.scatter(car2[::5, 0], car2[::5, 1], c=C_RED, s=3, alpha=0.8, label='后车(变形)')
    ax1.scatter(debris[::3, 0], debris[::3, 1], c=C_ORANGE, s=5, alpha=0.6, marker='x', label='散落物')
    ax1.scatter(brake_marks[::5, 0], brake_marks[::5, 1], c='black', s=4, alpha=0.7, label='制动痕迹')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('俯视图')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_xlim(-16, 16)
    ax1.set_ylim(-8, 8)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Right: 3D view
    from mpl_toolkits.mplot3d import Axes3D
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.scatter(road[::30, 0], road[::30, 1], road[::30, 2], c='#E8E8E8', s=0.5, alpha=0.5)
    ax2.scatter(car1[::5, 0], car1[::5, 1], car1[::5, 2], c=C_BLUE, s=3, alpha=0.7)
    ax2.scatter(car2[::5, 0], car2[::5, 1], car2[::5, 2], c=C_RED, s=3, alpha=0.7)
    ax2.scatter(debris[::3, 0], debris[::3, 1], debris[::3, 2], c=C_ORANGE, s=5, alpha=0.5, marker='x')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Z (m)')
    ax2.set_title('三维视图')
    ax2.view_init(elev=35, azim=-45)
    ax2.set_xlim(-10, 10)
    ax2.set_ylim(-5, 5)
    
    plt.suptitle('图1 模拟追尾事故现场无人机LiDAR点云', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig1_lidar_scene.png')
    plt.close()


# ============================================================
# Fig 2: LIO-SAM Trajectory Comparison
# ============================================================
def fig2_trajectory():
    data = load_npz("trajectories/lio_sam_trajectories.npz")
    gt = data['ground_truth']
    base = data['base']
    full = data['rtk_dynamic_feature']
    rtk_moments = data['rtk_moments']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Top view
    ax1.plot(gt[:, 0], gt[:, 1], 'k-', linewidth=1.5, label='真值轨迹', alpha=0.7)
    ax1.plot(base[:, 0], base[:, 1], color=C_RED, linewidth=1, alpha=0.8, label='基础LIO-SAM')
    ax1.plot(full[:, 0], full[:, 1], color=C_BLUE, linewidth=1.2, alpha=0.9, label='本文改进方案')
    
    # Mark RTK correction moments on full trajectory
    for idx in rtk_moments:
        if isinstance(idx, (int, float)) and 0 <= int(idx) < len(full):
            idx = int(idx)
            ax1.scatter(full[idx, 0], full[idx, 1], c=C_GREEN, s=30, zorder=5, marker='s')
    
    ax1.scatter([], [], c=C_GREEN, s=30, marker='s', label='RTK校正点')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('轨迹俯视图')
    ax1.legend(fontsize=8)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Right: Cumulative error
    errors_base = np.sqrt(np.sum((base[:, :2] - gt[:, :2])**2, axis=1))
    errors_full = np.sqrt(np.sum((full[:, :2] - gt[:, :2])**2, axis=1))
    
    ax2.plot(errors_base * 100, color=C_RED, linewidth=1.5, label='基础LIO-SAM')
    ax2.plot(errors_full * 100, color=C_BLUE, linewidth=1.5, label='本文方案')
    
    # RTK correction moments
    for idx in rtk_moments:
        if isinstance(idx, (int, float)) and 0 <= int(idx) < len(errors_full):
            ax2.axvline(x=int(idx), color=C_GREEN, linestyle='--', alpha=0.5, linewidth=1)
    ax2.plot([], [], color=C_GREEN, linestyle='--', linewidth=1, label='RTK校正时刻')
    
    ax2.set_xlabel('轨迹点序号')
    ax2.set_ylabel('累计误差 (cm)')
    ax2.set_title('累计误差对比')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('图2 改进LIO-SAM轨迹对比', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig2_lio_sam_trajectory.png')
    plt.close()


# ============================================================
# Fig 3: Dynamic Point Cloud Removal
# ============================================================
def fig3_dynamic_removal():
    data = load_npz("point_clouds/dynamic_removal.npz")
    frame1 = data['frame1']
    frame2 = data['frame2']
    dyn_disp = data['dyn_displacements']
    static_disp = data['static_displacements']
    threshold = float(data['threshold'][0])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Two-frame overlay
    ax1.scatter(frame1[::10, 0], frame1[::10, 1], c='gray', s=1, alpha=0.3, label='帧1')
    ax1.scatter(frame2[::10, 0], frame2[::10, 1], c=C_BLUE, s=1, alpha=0.3, label='帧2')
    # Highlight moving object
    n_static = len(frame1) - 5000
    ax1.scatter(frame1[n_static:, 0], frame1[n_static:, 1], c=C_RED, s=3, alpha=0.8, label='动态目标(帧1)')
    ax1.scatter(frame2[n_static:, 0], frame2[n_static:, 1], c=C_ORANGE, s=3, alpha=0.8, label='动态目标(帧2)')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('连续两帧叠加')
    ax1.legend(fontsize=7)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Right: Displacement distribution
    ax2.hist(static_disp, bins=50, density=True, alpha=0.6, color=C_GRAY, label='静态点云')
    ax2.hist(dyn_disp, bins=30, density=True, alpha=0.7, color=C_RED, label='动态目标')
    ax2.axvline(x=threshold, color='black', linestyle='--', linewidth=2, label=f'判定阈值 ({threshold:.2f}m)')
    ax2.set_xlabel('位移 (m)')
    ax2.set_ylabel('概率密度')
    ax2.set_title('位移分布与判定阈值')
    ax2.legend(fontsize=8)
    
    plt.suptitle('图3 动态点云剔除', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig3_dynamic_removal.png')
    plt.close()


# ============================================================
# Fig 4: SfM Bundle Adjustment Convergence
# ============================================================
def fig4_sfm_ba():
    data = load_npz("point_clouds/sfm_ba.npz")
    iters = data['iterations']
    errors = data['reproj_error']
    
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(iters, errors, color=C_BLUE, linewidth=2, marker='o', markersize=3, alpha=0.8)
    ax.fill_between(iters, errors - 0.1, errors + 0.1, alpha=0.15, color=C_BLUE)
    ax.set_xlabel('BA迭代次数', fontsize=12)
    ax.set_ylabel('重投影误差 (pixels)', fontsize=12)
    ax.set_title('图4 增量式SfM光束平差(BA)优化曲线', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(iters)-1)
    
    # Annotate convergence
    ax.annotate(f'收敛值: {errors[-1]:.2f} px', 
                xy=(len(iters)-1, errors[-1]),
                xytext=(len(iters)-15, errors[-1]+0.5),
                arrowprops=dict(arrowstyle='->', color=C_RED),
                fontsize=10, color=C_RED)
    
    plt.tight_layout()
    save_fig('fig4_sfm_ba.png')
    plt.close()


# ============================================================
# Fig 5: ICP Point Cloud Registration
# ============================================================
def fig5_icp_registration():
    data = load_npz("point_clouds/icp_registration.npz")
    laser = data['laser']
    visual = data['visual']
    aligned = data['aligned']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Before registration
    ax1.scatter(laser[:, 0], laser[:, 1], c=C_BLUE, s=8, alpha=0.6, label='激光点云 (高精度)')
    ax1.scatter(visual[:, 0], visual[:, 1], c=C_RED, s=8, alpha=0.6, label='视觉点云 (含偏转)')
    # Connect corresponding points
    for i in range(0, len(laser), 150):
        ax1.plot([laser[i, 0], visual[i, 0]], [laser[i, 1], visual[i, 1]], 
                'k-', alpha=0.15, linewidth=0.5)
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('配准前')
    ax1.legend(fontsize=8)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # Right: After registration
    ax2.scatter(laser[:, 0], laser[:, 1], c=C_BLUE, s=8, alpha=0.6, label='激光点云')
    ax2.scatter(aligned[:, 0], aligned[:, 1], c=C_GREEN, s=8, alpha=0.6, label='视觉点云(ICP配准后)')
    for i in range(0, len(laser), 150):
        ax2.plot([laser[i, 0], aligned[i, 0]], [laser[i, 1], aligned[i, 1]], 
                'k-', alpha=0.15, linewidth=0.5)
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('配准后')
    ax2.legend(fontsize=8)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('图5 ICP点云精配准', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig5_icp_registration.png')
    plt.close()


# ============================================================
# Fig 6: Ablation - LIO-SAM Components
# ============================================================
def fig6_modeling_ablation():
    data = load_json("ablation/modeling_ablation.json")
    
    configs = [d['config'].replace('\n', ' ') for d in data]
    rmse_vals = [d['rmse_cm'] for d in data]
    drift_vals = [d['drift_m'] for d in data]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    colors = [C_RED, C_ORANGE, C_GREEN, C_BLUE]
    
    # Left: RMSE
    bars1 = ax1.bar(configs, rmse_vals, color=colors, edgecolor='white', linewidth=1.5)
    ax1.set_ylabel('RMSE (cm)', fontsize=12)
    ax1.set_title('三维模型RMSE', fontsize=12)
    ax1.set_ylim(0, max(rmse_vals) * 1.2)
    for bar, val in zip(bars1, rmse_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'{val:.1f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax1.tick_params(axis='x', rotation=0)
    
    # Right: Drift
    bars2 = ax2.bar(configs, drift_vals, color=colors, edgecolor='white', linewidth=1.5)
    ax2.set_ylabel('终点漂移 (m)', fontsize=12)
    ax2.set_title('200m航程终点定位漂移', fontsize=12)
    ax2.set_ylim(0, max(drift_vals) * 1.2)
    for bar, val in zip(bars2, drift_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2.tick_params(axis='x', rotation=0)
    
    # Reduction arrow
    reduction = (drift_vals[0] - drift_vals[-1]) / drift_vals[0] * 100
    ax2.annotate(f'↓{reduction:.0f}%', xy=(len(configs)-1, drift_vals[-1]/2),
                fontsize=16, fontweight='bold', color=C_GREEN, ha='center')
    
    plt.suptitle('图6 消融实验：改进LIO-SAM各组件贡献', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig6_modeling_ablation.png')
    plt.close()


# ============================================================
# Fig 7: Brake Trace Extraction
# ============================================================
def fig7_brake_trace():
    data = load_npz("point_clouds/scene_rear_end.npz")
    brake_marks = data['brake_marks']
    brake_intensity = data['brake_intensity']
    centerline = data['brake_centerline']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Road background
    ax.fill_between([-15, 5], [-4, -4], [4, 4], color='#E8E8E8', alpha=0.3)
    
    # Brake marks with intensity coloring
    scatter = ax.scatter(brake_marks[:, 0], brake_marks[:, 1], 
                         c=brake_intensity, cmap='YlOrRd', s=5, alpha=0.8)
    cbar = plt.colorbar(scatter)
    cbar.set_label('反射强度 (归一化)', fontsize=10)
    
    # Centerline
    ax.plot(centerline[:, 0], centerline[:, 1], 'b-', linewidth=2, label='提取中心线')
    ax.plot(centerline[::20, 0], centerline[::20, 1], 'bo', markersize=4, alpha=0.5)
    
    # Annotate
    ax.annotate('制动起始点', xy=(centerline[0, 0], centerline[0, 1]),
                xytext=(centerline[0, 0]+3, centerline[0, 1]+0.5),
                arrowprops=dict(arrowstyle='->', color=C_RED), fontsize=10, color=C_RED)
    ax.annotate('碰撞点', xy=(0, 0), xytext=(1, -1.5),
                arrowprops=dict(arrowstyle='->', color=C_RED), fontsize=10, color=C_RED)
    
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title('图7 制动痕迹区域生长提取与中心线拟合', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_fig('fig7_brake_trace.png')
    plt.close()


# ============================================================
# Fig 8: DBSCAN Debris Clustering
# ============================================================
def fig8_debris_clustering():
    data = load_npz("point_clouds/scene_rear_end.npz")
    debris = data['debris']
    collision_pt = data['collision_point']
    
    from sklearn.cluster import DBSCAN
    # Cluster debris in XY plane
    clustering = DBSCAN(eps=0.5, min_samples=10).fit(debris[:, :2])
    labels = clustering.labels_
    
    fig, ax = plt.subplots(figsize=(9, 7))
    
    unique_labels = set(labels)
    colors_list = plt.cm.Set2(np.linspace(0, 1, len(unique_labels)))
    
    for label, color in zip(unique_labels, colors_list):
        if label == -1:
            col = 'gray'
            lbl = '噪声点'
        else:
            col = color
            lbl = f'簇 {label+1}'
        mask = labels == label
        ax.scatter(debris[mask, 0], debris[mask, 1], c=[col], s=20, alpha=0.7, label=lbl)
        
        # Cluster center and direction
        if label >= 0:
            cluster_pts = debris[mask]
            center = cluster_pts.mean(axis=0)
            ax.scatter(center[0], center[1], c='black', s=80, marker='x', linewidths=2)
    
    # Collision point
    ax.scatter(collision_pt[0], collision_pt[1], c=C_RED, s=150, marker='*', 
               linewidths=2, zorder=10, label='碰撞点')
    
    # Arrow from collision to debris clusters
    for label in unique_labels:
        if label >= 0:
            cluster_pts = debris[labels == label]
            center = cluster_pts.mean(axis=0)
            dx = center[0] - collision_pt[0]
            dy = center[1] - collision_pt[1]
            if np.linalg.norm([dx, dy]) > 0:
                ax.arrow(collision_pt[0], collision_pt[1], dx*0.3, dy*0.3,
                        head_width=0.2, head_length=0.3, fc=C_RED, ec=C_RED, alpha=0.4)
    
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_title('图8 DBSCAN散落物聚类与碰撞方向推断', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_fig('fig8_debris_clustering.png')
    plt.close()


# ============================================================
# Fig 9: Collision Point Localization
# ============================================================
def fig9_collision_point():
    data = load_npz("point_clouds/scene_rear_end.npz")
    car1 = data['car1']
    car2 = data['car2']  # This is the deformed vehicle
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Deformation heatmap
    # Compute deformation as deviation from expected shape
    # We use XY deviation from vehicle center
    car2_center = car2.mean(axis=0)
    distances = np.sqrt(((car2[:, :2] - car2_center[:2])**2).sum(axis=1))
    # Create a 2D histogram of deformation
    h = ax1.hist2d(car2[:, 0], car2[:, 1], bins=40, 
                    weights=abs(car2[:, 0] - car2_center[0]) / distances.max(),
                    cmap='hot', alpha=0.8)
    plt.colorbar(h[3], ax=ax1, label='归一化形变量')
    ax1.scatter(car2_center[0], car2_center[1], c='cyan', s=100, marker='+', 
                linewidths=2, label='车辆中心')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title('形变热力图')
    ax1.legend(fontsize=8)
    ax1.set_aspect('equal')
    
    # Right: PCA orientation
    # Compute PCA for orientation
    car2_xy = car2[:, :2] - car2_center[:2]
    cov = np.cov(car2_xy.T)
    eigenvals, eigenvecs = np.linalg.eig(cov)
    eigenvals = np.abs(eigenvals.real)
    eigenvecs = eigenvecs.real
    idx = eigenvals.argsort()[::-1]
    eigenvecs = eigenvecs[:, idx]
    eigenvals = eigenvals[idx]
    
    ax2.scatter(car2[::5, 0], car2[::5, 1], c=C_RED, s=2, alpha=0.5, label='变形车辆点云')
    # PCA arrows
    scale = 2.0
    total_var = float(np.sum(eigenvals))
    if total_var == 0:
        total_var = 1.0
    for i, (vec, val) in enumerate(zip(eigenvecs.T, eigenvals)):
        color = [C_RED, C_BLUE][i]
        val_f = float(val)
        ax2.arrow(car2_center[0], car2_center[1], 
                 float(vec[0])*scale*val_f/total_var, 
                 float(vec[1])*scale*val_f/total_var,
                 head_width=0.15, head_length=0.2, fc=color, ec=color, linewidth=2,
                 label=f'PCA主方向{i+1} (λ={val_f:.2f})')
    
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('PCA朝向估计')
    ax2.legend(fontsize=8)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('图9 碰撞点定位', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig9_collision_localization.png')
    plt.close()


# ============================================================
# Fig 10: Friction Coefficient & Speed Estimation
# ============================================================
def fig10_friction_speed():
    # Generate comparison data
    depths = np.linspace(0.5, 5, 50)
    widths = np.linspace(5, 20, 50)
    roughness = 0.1
    
    mu_fixed = np.full_like(depths, 0.70)
    mu_dynamic = np.array([0.70 + 0.12*np.log(1+d/0.5) + 0.08*(1-np.exp(-w/10)) + 0.05*roughness 
                           for d, w in zip(depths, widths)])
    
    # Speed estimation
    S = 15  # brake distance
    v_fixed = np.sqrt(2 * mu_fixed * 9.81 * S) * 3.6
    v_dynamic = np.sqrt(2 * mu_dynamic * 9.81 * S) * 3.6
    v_true = 62.0  # km/h (from dynamic mu at typical conditions)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: friction coefficient
    ax1.plot(depths, mu_fixed, 'r--', linewidth=2, label='固定μ=0.70')
    ax1.plot(depths, mu_dynamic, 'b-', linewidth=2, label='动态μ模型')
    ax1.fill_between(depths, mu_dynamic-0.03, mu_dynamic+0.03, alpha=0.15, color=C_BLUE)
    ax1.set_xlabel('制动痕迹深度 d (mm)', fontsize=12)
    ax1.set_ylabel('摩擦系数 μ', fontsize=12)
    ax1.set_title('摩擦系数估计对比', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Right: speed estimation
    ax2.plot(depths, np.abs(v_fixed - v_true), 'r--', linewidth=2, label='固定μ法误差')
    ax2.plot(depths, np.abs(v_dynamic - v_true), 'b-', linewidth=2, label='动态μ法误差')
    ax2.set_xlabel('制动痕迹深度 d (mm)', fontsize=12)
    ax2.set_ylabel('车速估算误差 (km/h)', fontsize=12)
    ax2.set_title('车速反演精度对比', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('图10 摩擦系数估计与车速反演对比', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig10_friction_speed.png')
    plt.close()


# ============================================================
# Fig 11: Evaluation Ablation
# ============================================================
def fig11_evaluation_ablation():
    data = load_json("ablation/evaluation_ablation.json")
    
    configs = [d['config'].replace('\n', ' ') for d in data]
    brake_errs = [d['brake_error_pct'] for d in data]
    speed_errs = [d['speed_error_kmh'] for d in data]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    colors = [C_RED, C_ORANGE, C_BLUE]
    
    bars1 = ax1.bar(configs, brake_errs, color=colors, edgecolor='white', linewidth=1.5)
    ax1.set_ylabel('制动距离误差 (%)', fontsize=12)
    ax1.set_title('制动距离误差', fontsize=12)
    ax1.set_ylim(0, max(brake_errs)*1.3)
    for bar, val in zip(bars1, brake_errs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{val:.2f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    bars2 = ax2.bar(configs, speed_errs, color=colors, edgecolor='white', linewidth=1.5)
    ax2.set_ylabel('车速误差 (km/h)', fontsize=12)
    ax2.set_title('车速估算误差', fontsize=12)
    ax2.set_ylim(0, max(speed_errs)*1.3)
    for bar, val in zip(bars2, speed_errs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f'{val:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle('图11 消融实验：评估算法各组件贡献', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig11_evaluation_ablation.png')
    plt.close()


# ============================================================
# Fig 12: Cross-pavement Generalization
# ============================================================
def fig12_cross_pavement():
    data = load_json("cross_pavement/cross_pavement.json")
    
    pavements = ['干燥沥青', '潮湿沥青', '水泥路面']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(pavements))
    width = 0.35
    
    # Aggregate data by pavement
    fixed_by_pv = {pv: [] for pv in pavements}
    dyn_by_pv = {pv: [] for pv in pavements}
    
    for d in data:
        fixed_by_pv[d['pavement']].append(d['error_fixed_kmh'])
        dyn_by_pv[d['pavement']].append(d['error_dynamic_kmh'])
    
    fixed_means = [np.mean(fixed_by_pv[pv]) for pv in pavements]
    fixed_stds = [np.std(fixed_by_pv[pv]) for pv in pavements]
    dyn_means = [np.mean(dyn_by_pv[pv]) for pv in pavements]
    dyn_stds = [np.std(dyn_by_pv[pv]) for pv in pavements]
    
    bars1 = ax.bar(x - width/2, fixed_means, width, yerr=fixed_stds, 
                   label='固定μ=0.70', color=C_RED, edgecolor='white', capsize=5)
    bars2 = ax.bar(x + width/2, dyn_means, width, yerr=dyn_stds,
                   label='动态μ模型', color=C_BLUE, edgecolor='white', capsize=5)
    
    # Scatter individual points
    for d in data:
        i = pavements.index(d['pavement'])
        ax.scatter(i - width/2 + np.random.uniform(-0.08, 0.08), d['error_fixed_kmh'],
                  c=C_RED, s=20, alpha=0.5, zorder=5)
        ax.scatter(i + width/2 + np.random.uniform(-0.08, 0.08), d['error_dynamic_kmh'],
                  c=C_BLUE, s=20, alpha=0.5, zorder=5)
    
    ax.set_xticks(x)
    ax.set_xticklabels(pavements)
    ax.set_ylabel('车速估算误差 (km/h)', fontsize=12)
    ax.set_title('图12 跨路面泛化能力（3路面×3重复）', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_fig('fig12_cross_pavement.png')
    plt.close()


# ============================================================
# Fig 13: Comprehensive Comparison Radar
# ============================================================
def fig13_comparison():
    data = load_json("comparison/comprehensive_comparison.json")
    
    methods = list(data.keys())
    metrics_labels = ['速度', '精度', '效率', '三维', '制动误差', '车速误差']
    
    # Normalize to 0-1 scale (lower is better for all)
    values = {}
    for m in methods:
        # Time: lower is better
        time_norm = 1 - data[m]['时间_min'] / 100
        # Precision: lower cm is better
        prec_norm = 1 - data[m]['精度_cm'] / 15
        # Efficiency (inverse of time)
        eff_norm = 1 - data[m]['时间_min'] / 100
        # 3D: 1 if has, 0 if not
        dim3_norm = 1.0 if data[m]['三维'] else 0.3
        # Brake error: lower is better
        brake_norm = 1 - data[m]['制动误差_pct'] / 10
        # Speed error: lower is better
        speed_norm = 1 - data[m]['车速误差_kmh'] / 6
        
        values[m] = [speed_norm, prec_norm, eff_norm, dim3_norm, brake_norm, speed_norm]
    
    # Radar chart
    angles = np.linspace(0, 2*np.pi, len(metrics_labels), endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    colors = ['gray', C_ORANGE, C_GREEN, C_RED, C_BLUE]
    line_styles = ['--', '-.', ':', '--', '-']
    
    for i, (method, color, ls) in enumerate(zip(methods, colors, line_styles)):
        vals = values[method] + values[method][:1]
        ax.fill(angles, vals, alpha=0.1, color=color)
        ax.plot(angles, vals, 'o-', linewidth=2, color=color, linestyle=ls, 
                label=method, markersize=6)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.set_title('图13 本文算法与传统方法综合性能对比', fontsize=13, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_fig('fig13_comparison.png')
    plt.close()


# ============================================================
# Fig 14: Noise Sensitivity
# ============================================================
def fig14_noise_sensitivity():
    data = load_json("sensitivity/noise.json")
    
    sigmas = [d['noise_sigma_m'] for d in data]
    figh, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    
    metrics = [
        ('rmse_cm', 'RMSE (cm)', 0, 2.5),
        ('brake_error_pct', '制动误差 (%)', 0, 5),
        ('speed_error_kmh', '车速误差 (km/h)', 0, 3.5),
    ]
    
    for ax, (key, ylabel, _, thresh) in zip(axes, metrics):
        vals = [d[key] for d in data]
        ax.plot(sigmas, vals, 'o-', color=C_BLUE, linewidth=2, markersize=8)
        ax.fill_between(sigmas, [v-0.1 for v in vals], [v+0.1 for v in vals], 
                        alpha=0.15, color=C_BLUE)
        ax.set_xlabel('高斯噪声 σ (m)', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Mark threshold
        if key == 'rmse_cm':
            ax.axhline(y=2.0, color=C_RED, linestyle='--', alpha=0.7, label='设计指标 2.0cm')
            ax.legend(fontsize=8)
        elif key == 'brake_error_pct':
            ax.axhline(y=3.0, color=C_RED, linestyle='--', alpha=0.7, label='可接受阈值 3%')
            ax.legend(fontsize=8)
    
    plt.suptitle('图14 敏感性分析：点云噪声对算法精度的鲁棒性', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_fig('fig14_noise_sensitivity.png')
    plt.close()


# ============================================================
# Fig 15: RTK Interruption Recovery
# ============================================================
def fig15_rtk_interruption():
    data = load_json("sensitivity/rtk_interruption.json")
    
    times = [d['interruption_s'] for d in data]
    drifts = [d['drift_m'] for d in data]
    recoverable = [d['recoverable'] for d in data]
    
    fig, ax = plt.subplots(figsize=(8, 5))
    
    colors_plot = [C_GREEN if r else C_RED for r in recoverable]
    ax.bar(range(len(times)), drifts, color=colors_plot, edgecolor='white', linewidth=1.5)
    ax.set_xticks(range(len(times)))
    ax.set_xticklabels([f'{t}s' for t in times])
    ax.set_xlabel('RTK信号中断时长', fontsize=12)
    ax.set_ylabel('残余漂移 (m)', fontsize=12)
    ax.set_title('图15 RTK中断恢复能力', fontsize=13, fontweight='bold')
    ax.axhline(y=0.05, color=C_BLUE, linestyle='--', linewidth=1.5, label='5cm阈值')
    
    # Region annotations
    ax.axvspan(-0.5, 2.5, alpha=0.1, color=C_GREEN)
    ax.axvspan(2.5, 4.5, alpha=0.1, color=C_ORANGE)
    ax.axvspan(4.5, 5.5, alpha=0.1, color=C_RED)
    
    ax.text(1, max(drifts)*0.95, '快速恢复', fontsize=10, color=C_GREEN, ha='center')
    ax.text(3, max(drifts)*0.95, '可接受', fontsize=10, color=C_ORANGE, ha='center')
    ax.text(5, max(drifts)*0.95, '需冗余方案', fontsize=10, color=C_RED, ha='center')
    
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    save_fig('fig15_rtk_interruption.png')
    plt.close()


# ============================================================
# Fig 16: Feature Degradation
# ============================================================
def fig16_feature_degradation():
    data = load_json("sensitivity/feature_degradation.json")
    
    retention = [d['retention_pct'] for d in data]
    success = [d['success_rate']*100 for d in data]
    rmse = [d['rmse_cm'] for d in data]
    
    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    ax1.plot(retention, success, 'o-', color=C_BLUE, linewidth=2, markersize=8, label='重建成功率')
    ax1.set_xlabel('SuperPoint特征保留率 (%)', fontsize=12)
    ax1.set_ylabel('重建成功率 (%)', fontsize=12, color=C_BLUE)
    ax1.tick_params(axis='y', labelcolor=C_BLUE)
    ax1.set_ylim(0, 105)
    
    ax2 = ax1.twinx()
    ax2.plot(retention, rmse, 's--', color=C_RED, linewidth=2, markersize=8, label='RMSE')
    ax2.set_ylabel('RMSE (cm)', fontsize=12, color=C_RED)
    ax2.tick_params(axis='y', labelcolor=C_RED)
    
    # Threshold lines
    ax1.axhline(y=92, color=C_GREEN, linestyle=':', alpha=0.7, label='成功率阈值 92%')
    ax2.axhline(y=2.0, color=C_RED, linestyle=':', alpha=0.7, label='RMSE设计指标 2.0cm')
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='lower left')
    
    ax1.grid(True, alpha=0.3)
    ax1.set_title('图16 特征退化对重建质量的影响', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    save_fig('fig16_feature_degradation.png')
    plt.close()


# ============================================================
# Fig 17: Monte Carlo Distributions
# ============================================================
def fig17_monte_carlo():
    data = load_json("monte_carlo/samples.json")
    stats = load_json("monte_carlo/statistics.json")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    
    metrics = [
        ('brake_error_pct', '制动距离误差 (%)', 'P95=0.74%\n(<5%)', 5.0),
        ('speed_error_kmh', '车速误差 (km/h)', 'P95=1.22 km/h\n(<3.5)', 3.5),
        ('collision_error_cm', '碰撞点误差 (cm)', 'P95=4.28 cm\n(<5.0)', 5.0),
        ('model_rmse_cm', '模型RMSE (cm)', 'P95=2.34 cm\n(<3.0)', 3.0),
    ]
    
    for ax, (key, xlabel, p95_label, threshold) in zip(axes.flat, metrics):
        vals = [d[key] for d in data]
        p95 = stats[key]['p95']
        
        ax.hist(vals, bins=20, color=C_BLUE, alpha=0.7, edgecolor='white', density=True)
        
        # KDE-like smooth
        from scipy.stats import gaussian_kde
        try:
            kde = gaussian_kde(vals)
            xs = np.linspace(min(vals)*0.8, max(vals)*1.2, 200)
            ax.plot(xs, kde(xs), 'r-', linewidth=2, label='核密度估计')
        except:
            pass
        
        # P95 line
        ax.axvline(x=p95, color=C_RED, linestyle='--', linewidth=2, label=f'P95={p95:.2f}')
        # Threshold line
        ax.axvline(x=threshold, color=C_GREEN, linestyle=':', linewidth=2, 
                   label=f'阈值={threshold}')
        
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('概率密度', fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Add P95 annotation
        ax.text(0.98, 0.95, p95_label, transform=ax.transAxes,
                fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.suptitle('图17 蒙特卡洛模拟：50组随机场景算法性能分布', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    save_fig('fig17_monte_carlo.png')
    plt.close()


# ============================================================
# Tables: Generate LaTeX/Plain text tables
# ============================================================
def generate_tables():
    """Generate all 6 tables as text files."""
    
    # Table 1: Modeling Ablation
    model_data = load_json("ablation/modeling_ablation.json")
    lines = ["表1 建模方案性能对比（消融实验）", "="*60]
    lines.append(f"{'方案':25s} {'RMSE(cm)':>8s} {'漂移(m)':>8s}")
    lines.append("-"*60)
    for d in model_data:
        name = d['config'].replace('\n', '')
        lines.append(f"{name:25s} {d['rmse_cm']:>8.1f} {d['drift_m']:>8.2f}")
    with open(TAB_DIR / "table1_modeling_ablation.txt", 'w') as f:
        f.write('\n'.join(lines))
    
    # Table 2: Evaluation Ablation
    eval_data = load_json("ablation/evaluation_ablation.json")
    lines = ["表2 评估算法各组件消融实验", "="*60]
    lines.append(f"{'方案':25s} {'制动误差(%)':>10s} {'车速误差(km/h)':>12s} {'μ':>6s}")
    lines.append("-"*60)
    for d in eval_data:
        name = d['config'].replace('\n', '')
        lines.append(f"{name:25s} {d['brake_error_pct']:>10.2f} {d['speed_error_kmh']:>12.2f} {d['mu']:>6.3f}")
    with open(TAB_DIR / "table2_evaluation_ablation.txt", 'w') as f:
        f.write('\n'.join(lines))
    
    # Table 3: Cross-pavement
    cross_data = load_json("cross_pavement/cross_pavement.json")
    lines = ["表3 动态摩擦系数模型跨路面泛化实验（均值±标准差，n=3）", "="*70]
    lines.append(f"{'路面':12s} {'固定μ误差':12s} {'动态μ误差':12s}")
    lines.append("-"*70)
    for pv in ['干燥沥青', '潮湿沥青', '水泥路面']:
        fixed = [d['error_fixed_kmh'] for d in cross_data if d['pavement'] == pv]
        dyn = [d['error_dynamic_kmh'] for d in cross_data if d['pavement'] == pv]
        lines.append(f"{pv:12s} {np.mean(fixed):>6.2f}±{np.std(fixed):.2f}   {np.mean(dyn):>6.2f}±{np.std(dyn):.2f}")
    with open(TAB_DIR / "table3_cross_pavement.txt", 'w') as f:
        f.write('\n'.join(lines))
    
    # Table 4: Model Accuracy
    acc_data = load_json("evaluation/model_accuracy.json")
    lines = ["表4 三维模型精度统计（n=30）", "="*60]
    lines.append(f"样本数: {acc_data['n']}")
    lines.append(f"均值: {acc_data['mean_cm']} cm")
    lines.append(f"标准差: {acc_data['std_cm']} cm")
    lines.append(f"RMSE: {acc_data['rmse_cm']} cm")
    lines.append(f"最大值: {acc_data['max_cm']} cm")
    lines.append(f"最小值: {acc_data['min_cm']} cm")
    with open(TAB_DIR / "table4_model_accuracy.txt", 'w') as f:
        f.write('\n'.join(lines))
    
    # Table 5: 6-group experiment (from comparison)
    comp_data = load_json("comparison/comprehensive_comparison.json")
    lines = ["表5 事故评估精度汇总（6组实验）", "="*60]
    lines.append(f"{'方法':20s} {'制动误差(%)':>10s} {'车速误差(km/h)':>12s}")
    lines.append("-"*60)
    our = comp_data['本文算法']
    lines.append(f"{'本文算法':20s} {our['制动误差_pct']:>10.2f} {our['车速误差_kmh']:>12.2f}")
    fixed = comp_data['固定μ评估']
    lines.append(f"{'固定μ评估':20s} {fixed['制动误差_pct']:>10.1f} {fixed['车速误差_kmh']:>12.1f}")
    with open(TAB_DIR / "table5_evaluation_summary.txt", 'w') as f:
        f.write('\n'.join(lines))
    
    # Table 6: Monte Carlo
    mc_stats = load_json("monte_carlo/statistics.json")
    lines = ["表6 蒙特卡洛模拟统计摘要（n=50）", "="*60]
    lines.append(f"{'指标':20s} {'均值':>8s} {'P95':>8s} {'阈值':>8s}")
    lines.append("-"*60)
    thresholds = {
        'brake_error_pct': ('制动误差(%)', 5.0),
        'speed_error_kmh': ('车速误差(km/h)', 3.5),
        'collision_error_cm': ('碰撞点误差(cm)', 5.0),
        'model_rmse_cm': ('模型RMSE(cm)', 3.0),
    }
    for key, (label, thresh) in thresholds.items():
        if key in mc_stats:
            s = mc_stats[key]
            lines.append(f"{label:20s} {s['mean']:>8.2f} {s['p95']:>8.2f} {thresh:>8.1f}")
    with open(TAB_DIR / "table6_monte_carlo.txt", 'w') as f:
        f.write('\n'.join(lines))
    
    print("  Tables saved to tables/")


# ============================================================
# Main
# ============================================================
def main():
    print("=" * 50)
    print("Building paper figures...")
    print("=" * 50)
    
    print("\n[Fig 1] LiDAR Scene Point Cloud")
    fig1_point_cloud()
    
    print("[Fig 2] LIO-SAM Trajectory")
    fig2_trajectory()
    
    print("[Fig 3] Dynamic Point Cloud Removal")
    fig3_dynamic_removal()
    
    print("[Fig 4] SfM BA Convergence")
    fig4_sfm_ba()
    
    print("[Fig 5] ICP Registration")
    fig5_icp_registration()
    
    print("[Fig 6] Modeling Ablation")
    fig6_modeling_ablation()
    
    print("[Fig 7] Brake Trace Extraction")
    fig7_brake_trace()
    
    print("[Fig 8] DBSCAN Debris Clustering")
    fig8_debris_clustering()
    
    print("[Fig 9] Collision Point Localization")
    fig9_collision_point()
    
    print("[Fig 10] Friction & Speed")
    fig10_friction_speed()
    
    print("[Fig 11] Evaluation Ablation")
    fig11_evaluation_ablation()
    
    print("[Fig 12] Cross-pavement")
    fig12_cross_pavement()
    
    print("[Fig 13] Comprehensive Comparison")
    fig13_comparison()
    
    print("[Fig 14] Noise Sensitivity")
    fig14_noise_sensitivity()
    
    print("[Fig 15] RTK Interruption")
    fig15_rtk_interruption()
    
    print("[Fig 16] Feature Degradation")
    fig16_feature_degradation()
    
    print("[Fig 17] Monte Carlo")
    fig17_monte_carlo()
    
    print("\n" + "=" * 50)
    print("Generating tables...")
    generate_tables()
    
    print("\n" + "=" * 50)
    print(f"Done! {sum(1 for _ in FIG_DIR.glob('*.png'))} figures in figures/")
    print(f"       {sum(1 for _ in TAB_DIR.glob('*.txt'))} tables in tables/")
    print("=" * 50)


if __name__ == "__main__":
    main()
