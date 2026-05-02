#!/usr/bin/env python3
"""
联邦学习情感分析系统 - 完整演示脚本
"""

import sys
import os
import time
import threading
import subprocess
import multiprocessing
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import load_config


def print_banner():
    print("""
╔═══════════════════════════════════════════════════════════════╗
║           联邦学习情感分析系统 - 完整演示                        ║
╠═══════════════════════════════════════════════════════════════╣
║  核心功能:                                                    ║
║    1. 联邦学习框架 - 多设备协同训练，不上传原始数据         ║
║    2. 差分隐私保护 - 自适应噪声机制，保护数据隐私            ║
║    3. 知识蒸馏压缩 - 教师-学生模型，适配端侧推理          ║
║    4. 可视化监控 - 实时展示聚合效果和隐私预算                ║
╚═══════════════════════════════════════════════════════════════╝
    """)


def run_server_process(queue):
    try:
        from server.api import app, init_server
        from common.config import load_config
        
        config = load_config()
        init_server(config)
        
        server_config = config.get('server', {})
        host = server_config.get('host', '127.0.0.1')
        port = server_config.get('port', 5000)
        
        queue.put(('server_started', f"http://{host}:{port}"))
        app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
    except Exception as e:
        queue.put(('error', str(e)))


def run_dashboard_process(queue, server_url):
    try:
        from visualization.dashboard import create_dashboard_app
        
        app = create_dashboard_app(server_url)
        queue.put(('dashboard_started', "http://127.0.0.1:8080"))
        app.run(host='0.0.0.0', port=8080, debug=False, threaded=True, use_reloader=False)
    except Exception as e:
        queue.put(('error', str(e)))


def run_client(client_id, server_url, config, data_size, num_rounds):
    try:
        from client.client import FederatedClient
        from common.data import generate_sample_data, SentimentDataset, create_dataloaders
        
        texts, labels = generate_sample_data(num_samples=data_size, num_classes=3)
        dataset = SentimentDataset(texts, labels)
        dataloader = create_dataloaders(dataset, batch_size=32)
        
        client = FederatedClient(client_id=client_id, config=config, server_url=server_url)
        
        if not client.register():
            print(f"[Client {client_id}] 注册失败")
            return
        
        print(f"[Client {client_id}] 注册成功，数据量: {len(dataset)}")
        
        for round_num in range(num_rounds):
            print(f"[Client {client_id}] 第 {round_num + 1} 轮训练...")
            result = client.participate_in_round(dataloader, dataset.vocab)
            
            if result and result.get('success'):
                summary = client.get_training_summary()
                if summary.get('training_history'):
                    latest = summary['training_history'][-1]
                    print(f"[Client {client_id}] 第 {round_num + 1} 轮完成 - 准确率: {latest.get('final_accuracy', 0):.4f}")
            else:
                print(f"[Client {client_id}] 第 {round_num + 1} 轮失败")
                break
        
        client.close()
        print(f"[Client {client_id}] 断开连接")
        
    except Exception as e:
        print(f"[Client {client_id}] 错误: {e}")


def wait_for_server(server_url, timeout=30):
    print(f"等待服务器启动...")
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            response = requests.get(f"{server_url}/api/status", timeout=2)
            if response.status_code == 200:
                return True
        except:
            pass
        time.sleep(1)
    
    return False


def main():
    print_banner()
    
    config = load_config()
    server_config = config.get('server', {})
    server_url = f"http://{server_config.get('host', '127.0.0.1')}:{server_config.get('port', 5000)}"
    
    print("=" * 70)
    print("步骤 1: 启动联邦学习服务器")
    print("=" * 70)
    
    manager = multiprocessing.Manager()
    server_queue = manager.Queue()
    
    server_process = multiprocessing.Process(
        target=run_server_process,
        args=(server_queue,)
    )
    server_process.start()
    
    msg = server_queue.get()
    if msg[0] == 'server_started':
        print(f"服务器已启动: {msg[1]}")
    
    if not wait_for_server(server_url):
        print("错误: 服务器启动超时")
        server_process.terminate()
        return
    
    print()
    
    print("=" * 70)
    print("步骤 2: 启动可视化仪表板")
    print("=" * 70)
    
    dashboard_queue = manager.Queue()
    dashboard_process = multiprocessing.Process(
        target=run_dashboard_process,
        args=(dashboard_queue, server_url)
    )
    dashboard_process.start()
    
    msg = dashboard_queue.get()
    if msg[0] == 'dashboard_started':
        print(f"可视化仪表板已启动: {msg[1]}")
    print()
    
    print("=" * 70)
    print("步骤 3: 启动多个客户端 (模拟边缘设备)")
    print("=" * 70)
    
    num_clients = 3
    num_rounds = 3
    data_size_per_client = 200
    
    print(f"启动 {num_clients} 个客户端，每个客户端 {data_size_per_client} 条数据")
    print(f"每个客户端参与 {num_rounds} 轮训练")
    print()
    
    client_processes = []
    for i in range(num_clients):
        client_id = f"demo_client_{i+1}"
        print(f"启动客户端 {client_id}...")
        
        client_process = multiprocessing.Process(
            target=run_client,
            args=(client_id, server_url, config, data_size_per_client, num_rounds)
        )
        client_processes.append(client_process)
        client_process.start()
        time.sleep(0.5)
    
    print()
    print("=" * 70)
    print("系统运行说明")
    print("=" * 70)
    print()
    print(f"🌐 联邦服务器: {server_url}")
    print(f"📊 可视化仪表板: http://127.0.0.1:8080")
    print(f"👥 客户端数量: {num_clients}")
    print(f"🔄 训练轮次: {num_rounds}")
    print()
    print("请在浏览器中打开可视化仪表板查看实时监控:")
    print(f"  http://127.0.0.1:8080")
    print()
    print("功能特性:")
    print("  ✅ 联邦学习 - 各客户端独立训练，仅上传模型更新")
    print("  ✅ 差分隐私 - 自适应噪声机制，保护数据隐私")
    print("  ✅ 知识蒸馏 - 教师模型压缩，适配端侧推理")
    print("  ✅ 可视化监控 - 实时展示准确率、隐私预算、聚合质量")
    print()
    
    print("等待客户端训练完成...")
    print()
    
    for i, process in enumerate(client_processes):
        process.join()
        print(f"客户端 {i+1} 已完成")
    
    print()
    print("=" * 70)
    print("演示完成")
    print("=" * 70)
    print()
    print("训练完成后，您可以:")
    print(f"  1. 在可视化仪表板查看训练结果")
    print(f"  2. 启动更多客户端继续训练")
    print(f"  3. 修改配置文件调整参数 (config/config.yaml)")
    print()
    print("按 Ctrl+C 停止所有服务...")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print()
        print("正在停止服务...")
        
        for process in client_processes:
            if process.is_alive():
                process.terminate()
        
        if dashboard_process.is_alive():
            dashboard_process.terminate()
        
        if server_process.is_alive():
            server_process.terminate()
        
        print("所有服务已停止")


if __name__ == '__main__':
    main()
