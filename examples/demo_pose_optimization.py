import torch
import torch.nn as nn
import numpy as np
import imageio
import os
import matplotlib.pyplot as plt
import sys
import math

# ================= 1. 环境准备 =================
current_dir = os.getcwd()
if os.path.exists(os.path.join(current_dir, 'soft_renderer')):
    if current_dir in sys.path:
        sys.path.remove(current_dir)
import soft_renderer as sr
print(f"[Check] Loaded SoftRas v{sr.__version__}")

# ================= 2. 核心工具：手动透视与归一化 =================
# def manual_perspective_projection(mesh, fov=60):
#     vertices = mesh.vertices
#     x, y, z = vertices[:, :, 0], vertices[:, :, 1], vertices[:, :, 2]
#
#     f = 1.0 / math.tan(math.radians(fov) / 2.0)
#     z_inv = 1.0 / (z + 1e-5)
#
#     x_proj = x * z_inv * f
#     y_proj = y * z_inv * f
#
#     out_vertices = torch.stack([x_proj, y_proj, z], dim=2)
#
#     if hasattr(mesh, '_vertices'): mesh._vertices = out_vertices
#     else: mesh.vertices = out_vertices
#     return mesh
#
# def normalize_mesh(mesh):
#     if hasattr(mesh, '_vertices'): vertices = mesh._vertices
#     else: vertices = mesh.vertices
#
#     v_min, v_max = vertices.min(dim=1)[0], vertices.max(dim=1)[0]
#     center = (v_min + v_max) / 2
#     vertices = vertices - center.unsqueeze(1)
#
#     max_dist = torch.sqrt((vertices ** 2).sum(dim=-1)).max()
#     scale = 1.0 / (max_dist + 1e-6)
#     vertices = vertices * scale * 0.9
#
#     if hasattr(mesh, '_vertices'): mesh._vertices = vertices
#     else: mesh.vertices = vertices
#     return mesh

# ================= 3. 渲染器 =================
class ManualSoftRenderer(nn.Module):
    def __init__(self, device, image_size=256, sigma=1e-4, gamma=1e-4):
        super().__init__()
        self.lighting = sr.Lighting()
        self.look_at = sr.LookAt(perspective=True)
        self.rasterizer = sr.SoftRasterizer(image_size=image_size, sigma_val=sigma, gamma_val=gamma)

    def set_eyes_from_angles(self, dist, elev, azim):
        self.look_at.set_eyes_from_angles(dist, elev, azim)

    def forward(self, mesh):
        mesh = self.lighting(mesh)
        mesh = self.look_at(mesh)
        # mesh = manual_perspective_projection(mesh, fov=60)
        return self.rasterizer(mesh)

# ================= 4. 关键：混合 Loss 函数 =================
def compute_loss(pred, target):
    """
    混合 Loss：
    1. IoU Loss: 负责把轮廓拉到一起 (全局定位)
    2. RGB Loss: 负责把花纹对齐 (精细调整)
    """
    # 取 Alpha 通道 (轮廓)
    pred_alpha = pred[:, 3]
    target_alpha = target[:, 3]
    
    # 计算 IoU (交并比) Loss
    intersection = (pred_alpha * target_alpha).sum()
    union = (pred_alpha + target_alpha - pred_alpha * target_alpha).sum()
    loss_iou = 1.0 - intersection / (union + 1e-6)
    
    # 计算 RGB Loss (只比较有物体的地方)
    pred_rgb = pred[:, :3]
    target_rgb = target[:, :3]
    # 使用 target alpha 作为掩码，只关心物体覆盖的区域
    mask = target_alpha.unsqueeze(1)
    loss_rgb = torch.sum((pred_rgb - target_rgb)**2 * mask) / (torch.sum(mask) + 1e-6)
    
    # 组合: 0.3 * IoU + 0.7 * RGB
    # IoU 权重不需要太大，只要能把物体拉回来就行
    return 0.3 * loss_iou + 0.7 * loss_rgb

# ================= 5. 主程序 =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR) 
OUTPUT_DIR = os.path.join(ROOT_DIR, 'data', 'results', 'spot_pose_stable')

possible_paths = [
    os.path.join(ROOT_DIR, 'data', 'obj', 'spot', 'spot_triangulated.obj'),
    os.path.join('data', 'obj', 'spot', 'spot_triangulated.obj'),
    os.path.join('../data', 'obj', 'spot', 'spot_triangulated.obj'),
]
MESH_PATH = None
for p in possible_paths:
    if os.path.exists(p): MESH_PATH = p; break

if not MESH_PATH: sys.exit(1)
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# Helper for data moving
def force_mesh_to_device(mesh, device):
    if hasattr(mesh, 'to'):
        try: return mesh.to(device)
        except: pass
    attrs = ['vertices', 'faces', 'textures']
    for attr in attrs:
        if not hasattr(mesh, attr): continue
        val = getattr(mesh, attr)
        if val is None: continue
        target = val.to(device)
        if hasattr(mesh, '_' + attr): setattr(mesh, '_' + attr, target)
        elif hasattr(val, 'data'): val.data = target
        else:
            try: mesh.__dict__[attr] = target
            except: pass
    return mesh

class PoseOptimizationDemo:
    def __init__(self):
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
        print(f"Loading model: {MESH_PATH}")
        self.mesh = sr.Mesh.from_obj(MESH_PATH, load_texture=True, texture_res=32, texture_type='surface')
        self.mesh = force_mesh_to_device(self.mesh, self.device)
        # self.mesh = normalize_mesh(self.mesh)

        print("Initializing Renderers...")
        # 渲染器 A: Sharp (清晰) - 用来生成 Target 和最终展示
        self.renderer_sharp = ManualSoftRenderer(self.device, image_size=256, sigma=1e-4, gamma=1e-4)
        
        # 渲染器 B: Soft (模糊) - 【关键】用来训练！
        # sigma=1e-3 提供了更大的梯度范围，让优化器能“摸”到正确的方向
        self.renderer_train = ManualSoftRenderer(self.device, image_size=256, sigma=1e-3, gamma=1e-3)
        
        self.renderer_sharp.to(self.device)
        self.renderer_train.to(self.device)

    def generate_target_image(self):
        if hasattr(self.mesh, 'reset_matrix'): self.mesh.reset_matrix()
        self.renderer_sharp.set_eyes_from_angles(2.5, 20.0, 45.0)
        # 【新增】设置 at 参数为 [0, 0.5, 0]
        self.renderer_sharp.look_at.set_at([0, 0.5, 0])
        with torch.no_grad():
            target_image = self.renderer_sharp(self.mesh)
        
        imageio.imsave(os.path.join(OUTPUT_DIR, 'target.png'), 
                       (target_image[0].permute(1,2,0).cpu().numpy() * 255).astype(np.uint8))
        return target_image

    def run(self):
        target_image = self.generate_target_image()
        target_vis = target_image[0].permute(1, 2, 0).detach().cpu().numpy()
        col1 = (target_vis[:, :, : 3] * target_vis[:, :, 3:] * 255).astype(np.uint8)

        # 初始化可优化的相机参数
        opt_dist = torch.tensor([2.5], device=self.device, requires_grad=True)
        opt_elev = torch.tensor([20.0], device=self.device, requires_grad=True)
        opt_azim = torch.tensor([45.0], device=self.device, requires_grad=True)

        # 【新增】初始化可优化的 at 参数 (相机朝向点)
        opt_at_x = torch.tensor([0.0], device=self.device, requires_grad=True)
        opt_at_y = torch.tensor([0.5], device=self.device, requires_grad=True)
        opt_at_z = torch.tensor([0.0], device=self.device, requires_grad=True)

        # 【修改】分开设置不同参数的学习率
        optimizer = torch.optim.Adam([
            {'params': [opt_dist], 'lr': 0.5},  # 距离参数
            {'params': [opt_elev, opt_azim], 'lr': 1.0},  # 角度参数
            {'params': [opt_at_x, opt_at_y, opt_at_z], 'lr': 0.05}  # at 参数（较小学习率）
        ])

        print("Starting optimization (Stable Mode with at parameter)...")
        gif_path = os.path.join(OUTPUT_DIR, 'final_result.gif')
        writer = imageio.get_writer(gif_path, mode='I', duration=0.1)

        for i in range(100):
            optimizer.zero_grad()

            # 【关键】构建 at 向量
            at = torch.stack([opt_at_x, opt_at_y, opt_at_z], dim=-1)

            # 更新相机
            self.renderer_sharp.set_eyes_from_angles(opt_dist, opt_elev, opt_azim)
            self.renderer_train.set_eyes_from_angles(opt_dist, opt_elev, opt_azim)

            # 【新增】设置 at 参数
            self.renderer_sharp.look_at.set_at(at)
            self.renderer_train.look_at.set_at(at)

            # 使用模糊的 renderer_train 进行前向传播
            pred_train = self.renderer_train(self.mesh)

            # 使用混合 Loss
            loss = compute_loss(pred_train, target_image)

            loss.backward()
            optimizer.step()

            if i % 2 == 0:
                print(f"Step {i: 03d}:  Loss={loss.item():.6f} | "
                      f"dist,elev,azim=[{opt_dist.item():.4f},{opt_elev.item():.4f},{opt_azim.item():.4f}] | "
                      f"at=[{opt_at_x.item():.4f}, {opt_at_y.item():.4f}, {opt_at_z.item():.4f}]")

                # 为了可视化好看，还是用清晰的渲染器画图
                with torch.no_grad():
                    pred_vis = self.renderer_sharp(self.mesh)

                p_vis = pred_vis[0].permute(1, 2, 0).detach().cpu().numpy()
                col2 = (p_vis[:, :, :3] * p_vis[:, :, 3:] * 255).astype(np.uint8)

                # Error Heatmap
                diff = (pred_vis[:, :3] - target_image[:, :3]).pow(2).mean(dim=1).squeeze()
                diff = diff / (diff.max() + 1e-6)
                heatmap = plt.cm.inferno(diff.detach().cpu().numpy())
                col4 = (heatmap[:, :, :3] * 255).astype(np.uint8)

                sep = np.ones((256, 2, 3), dtype=np.uint8) * 255
                canvas = np.concatenate([col1, sep, col2, sep, col4], axis=1)
                writer.append_data(canvas)

        writer.close()
        print(f"Done! GIF saved to:  {gif_path}")

if __name__ == '__main__':
    demo = PoseOptimizationDemo()
    demo.run()
