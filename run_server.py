#!/usr/bin/env python3
"""
联邦学习情感分析系统 - 服务器启动脚本
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server.api import app, init_server
from common.config import load_config


def main():
    print("=" * 60)
    print("联邦学习情感分析系统 - 服务器")
    print("=" * 60)
    print()
    
    config = load_config()
    init_server(config)
    
    server_config = config.get('server', {})
    host = server_config.get('host', '127.0.0.1')
    port = server_config.get('port', 5000)
    
    print(f"服务器配置:")
    print(f"  - 主机: {host}")
    print(f"  - 端口: {port}")
    print(f"  - 最大轮次: {server_config.get('max_rounds', 10)}")
    print(f"  - 最小客户端数: {server_config.get('min_clients', 2)}")
    print(f"  - 聚合策略: {server_config.get('aggregation_strategy', 'fedavg')}")
    print()
    
    dp_config = config.get('differential_privacy', {})
    print(f"差分隐私配置:")
    print(f"  - 启用: {dp_config.get('enabled', True)}")
    print(f"  - Epsilon: {dp_config.get('epsilon', 1.0)}")
    print(f"  - Delta: {dp_config.get('delta', 1e-5)}")
    print(f"  - 自适应噪声: {dp_config.get('adaptive_noise', True)}")
    print()
    
    kd_config = config.get('knowledge_distillation', {})
    print(f"知识蒸馏配置:")
    print(f"  - 启用: {kd_config.get('enabled', True)}")
    print(f"  - 温度: {kd_config.get('temperature', 3.0)}")
    print(f"  - Alpha: {kd_config.get('alpha', 0.7)}")
    print()
    
    print("=" * 60)
    print(f"服务器正在启动: http://{host}:{port}")
    print("=" * 60)
    print()
    print("API端点:")
    print(f"  - GET  /api/status          - 获取服务器状态")
    print(f"  - POST /api/register        - 客户端注册")
    print(f"  - POST /api/unregister      - 客户端注销")
    print(f"  - GET  /api/global_model    - 获取全局模型")
    print(f"  - POST /api/upload_update   - 上传模型更新")
    print(f"  - POST /api/aggregate       - 触发模型聚合")
    print(f"  - GET  /api/metrics         - 获取训练指标")
    print(f"  - GET  /api/privacy_budget  - 获取隐私预算")
    print()
    print("提示: 请在另一个终端运行客户端脚本进行连接")
    print()
    
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == '__main__':
    main()
