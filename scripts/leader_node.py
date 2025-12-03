import numpy as np
import pyarrow as pa
from dora import Node
from slobot.feetech import Feetech

def main():
    node = Node()
    print("LEADER: 连接真机中 (无力矩模式)...")
    
    leader_arm = None
    try:
        # 尝试连接
        leader_arm = Feetech(torque=False, connect=True)
        print("LEADER: ✅ 连接成功")
    except Exception as e:
        print(f"LEADER Error: 连接失败 ({e})")
        print("LEADER: 进入【空跑模式】，仅发送全0数据以维持仿真运行")

    for event in node:
        if event["type"] == "INPUT" and event["id"] == "tick":
            try:
                if leader_arm:
                    # 正常读取
                    qpos_list = leader_arm.get_qpos()
                    qpos_np = np.array(qpos_list, dtype=np.float32)
                else:
                    # 空跑模式 (发送全0，防止下游节点没数据而退出)
                    qpos_np = np.zeros(6, dtype=np.float32)

                node.send_output("qpos", pa.array(qpos_np))
            except Exception as e:
                # 忽略单帧错误，绝不退出
                print(f"LEADER Warning: {e}")
                continue 

if __name__ == "__main__":
    main()
