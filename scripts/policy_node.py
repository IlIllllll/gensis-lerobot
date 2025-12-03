import torch
import numpy as np
import pyarrow as pa
import time
import os
from pathlib import Path
from dora import Node

# 兼容不同版本的 LeRobot 库引用
try:
    from lerobot.policies.act.modeling_act import ACTPolicy
except ImportError:
    from lerobot.policies.act import ACTPolicy

def main():
    node = Node()
    print("POLICY: 初始化中...")

    # --- 模型权重路径定位 ---
    # 优先查找 checkpoints/last，如果不存在则回退查找 outputs/train
    project_root = Path(__file__).parent.parent.absolute()
    pretrained_path = project_root / "dataflow/outputs/train/checkpoints/last/pretrained_model"
    
    if not pretrained_path.exists():
        print(f"POLICY: 默认路径 {pretrained_path} 未找到，尝试搜索备用路径...")
        fallback_path = project_root / "dataflow/outputs/train"
        if (fallback_path / "config.json").exists():
            pretrained_path = fallback_path
        else:
            print(f"POLICY Error: 无法定位模型权重 (需包含 config.json)")
            return

    print(f"POLICY: 加载模型 -> {pretrained_path}")

    try:
        policy = ACTPolicy.from_pretrained(pretrained_path)
        policy.eval()
    except Exception as e:
        print(f"POLICY Error: 加载异常 ({e})")
        return
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy.to(device)
    print(f"POLICY: 模型就绪 (Device: {device})，等待观测数据...")

    buffer = {}

    for event in node:
        if event["type"] == "INPUT":
            key = event["id"]
            val = event["value"].to_numpy()

            if key == "image":
                # 还原图像形状 (H, W, C) 并确保类型为 uint8
                buffer["image"] = val.reshape((480, 640, 3)).astype(np.uint8)
            elif key == "sim_qpos":
                buffer["state"] = val.astype(np.float32)

            # 当观测数据 (图像 + 状态) 齐备时进行推理
            if "image" in buffer and "state" in buffer:
                # --- 数据预处理 ---
                # 图像归一化: [0, 255] -> [0, 1]，并调整为 (B, C, H, W)
                img_np = buffer["image"]
                img_tensor = torch.from_numpy(img_np).float() / 255.0
                img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(device)

                # 状态向量调整: (D,) -> (B, D)
                state_np = buffer["state"]
                state_tensor = torch.from_numpy(state_np).float().unsqueeze(0).to(device)

                # 构造符合 LeRobot 输入规范的 batch
                batch = {
                    "observation.images.phone": img_tensor,
                    "observation.state": state_tensor,
                }

                # --- 模型推理 ---
                try:
                    with torch.no_grad():
                        action = policy.select_action(batch)
                except Exception as e:
                    print(f"POLICY Inference Error: {e}")
                    buffer = {} 
                    continue

                # --- 后处理 ---
                # 移除 Batch 维度，转回 CPU Numpy
                if action.dim() > 1:
                    action = action.squeeze(0)
                
                action_np = action.cpu().numpy()
                
                # 发送动作给仿真节点
                node.send_output("action", pa.array(action_np))
                buffer = {}

if __name__ == "__main__":
    main()
