#!/usr/bin/env python3
"""
联邦学习情感分析系统 - 可视化仪表板启动脚本
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from visualization.dashboard import create_dashboard_app
from common.config import load_config


def main():
    print("=" * 60)
    print("联邦学习情感分析系统 - 可视化仪表板")
    print("=" * 60)
    print()
    
    config = load_config()
    server_config = config.get('server', {})
    
    server_host = server_config.get('host', '127.0.0.1')
    server_port = server_config.get('port', 5000)
    server_url = f"http://{server_host}:{server_port}"
    
    dashboard_port = 8080
    
    print(f"仪表板配置:")
    print(f"  - 联邦服务器地址: {server_url}")
    print(f"  - 仪表板端口: {dashboard_port}")
    print()
    
    app = create_dashboard_app(server_url)
    
    print("=" * 60)
    print(f"仪表板正在启动: http://127.0.0.1:{dashboard_port}")
    print("=" * 60)
    print()
    print("功能说明:")
    print("  1. 服务器状态监控 - 显示当前轮次、客户端数量等")
    print("  2. 隐私预算状态 - 显示各客户端隐私预算消耗")
    print("  3. 聚合质量监控 - 显示模型更新相似度")
    print("  4. 准确率趋势图 - 显示各客户端模型准确率变化")
    print("  5. 隐私预算消耗图 - 显示隐私预算随时间变化")
    print("  6. 客户端列表 - 显示详细的客户端信息")
    print()
    print("控制面板:")
    print("  - 手动刷新: 立即刷新所有数据")
    print("  - 自动刷新: 每5秒自动刷新数据")
    print("  - 重置服务器: 清除所有客户端和训练数据")
    print()
    print("提示: 请确保联邦服务器已启动")
    print()
    
    app.run(host='0.0.0.0', port=dashboard_port, debug=False, threaded=True)


if __name__ == '__main__':
    main()
