import os
import argparse
from pathlib import Path
from dora import Node

# 兼容旧版本导入路径
try:
    from lerobot.policies.act.configuration_act import ACTConfig
except ImportError:
    from lerobot.policies.act import ACTConfig

from lerobot.configs.default import DatasetConfig, WandBConfig, ImageTransformsConfig
from lerobot.scripts.train import init_logging, train, TrainPipelineConfig

# 默认配置
DEFAULT_DATASET_ID = "slobot/dora_collection_01"
DEFAULT_DATA_DIR = "data"
DEFAULT_OUTPUT_DIR = "outputs/train"

# 关闭命令行输出
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def main():
    node = Node()
    print("TRAINER: 节点启动 (手动清理版 | 5万步)...")

    # 1. 智能路径处理
    raw_data_dir = os.getenv("LOCAL_DATA_DIR", DEFAULT_DATA_DIR)
    local_data_dir = Path(raw_data_dir).absolute()
    
    if not local_data_dir.exists() and (Path("..") / raw_data_dir).exists():
        local_data_dir = (Path("..") / raw_data_dir).absolute()
        print(f"TRAINER: ⚠️ 自动修正数据路径 -> {local_data_dir}")

    dataset_repo_id = os.getenv("DATASET_REPO_ID", DEFAULT_DATASET_ID)
    output_dir = Path(os.getenv("OUTPUT_DIR", DEFAULT_OUTPUT_DIR)).absolute()
    
    # 默认步数设为 80000
    training_steps = int(os.getenv("TRAIN_STEPS", 80000))
    batch_size = int(os.getenv("BATCH_SIZE", 8))

    init_logging()

    print(f"TRAINER: 🚀 开始训练任务")
    print(f"TRAINER: 🎯 目标步数: {training_steps}")
    print(f"TRAINER: 📂 数据源 -> {local_data_dir}")
    print(f"TRAINER: 💾 输出 -> {output_dir}")

    # ⚠️ 提醒：因为去掉了自动清理，如果 output_dir 存在，LeRobot 会报错 FileExistsError
    if output_dir.exists():
        print(f"TRAINER: ⚠️ 注意：输出目录 {output_dir} 已存在。")
        print("TRAINER: 请确保你已经手动删除或备份了它，否则训练将失败。")

    # 2. 配置数据集
    dataset_config = DatasetConfig(
        repo_id=dataset_repo_id,
        root=local_data_dir,
        image_transforms=ImageTransformsConfig(
            enable=False 
        ),
        video_backend='pyav',
    )

    # 3. 配置 ACT 策略
    policy_config = ACTConfig(
        dim_model=512,
        n_action_steps=50, 
        chunk_size=50,     
        dropout=0.1,
        n_heads=8,
        n_encoder_layers=4,
        n_decoder_layers=1,
        repo_id="slobot/act_model_v1",
        push_to_hub=False 
    )

    # 4. 配置训练管线
    cfg = TrainPipelineConfig(
        dataset=dataset_config,
        policy=policy_config,
        output_dir=output_dir,
        batch_size=batch_size,
        steps=training_steps,
        eval_freq=0, 
        save_freq=8000,      
        log_freq=100,        
        wandb=WandBConfig(
            enable=False, 
            project="slobot_act",
        ),
        resume=False,
    )

    # 5. 执行训练
    try:
        train(cfg)
        print("TRAINER: ✅ 训练完成！")
    except Exception as e:
        print(f"TRAINER: ❌ 训练过程中发生错误: {e}")
        raise e

if __name__ == "__main__":
    main()
