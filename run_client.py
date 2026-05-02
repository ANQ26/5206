#!/usr/bin/env python3
"""
联邦学习情感分析系统 - 客户端启动脚本
"""

import sys
import os
import argparse
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from client.client import FederatedClient
from common.config import load_config
from common.data import generate_sample_data, SentimentDataset, create_dataloaders
from common.models import TeacherModel, StudentModel


def main():
    parser = argparse.ArgumentParser(description='联邦学习客户端')
    parser.add_argument('--client-id', type=str, default=None, help='客户端ID')
    parser.add_argument('--server', type=str, default=None, help='服务器地址')
    parser.add_argument('--data-size', type=int, default=200, help='本地数据量')
    parser.add_argument('--epochs', type=int, default=None, help='本地训练轮次')
    parser.add_argument('--enable-dp', action='store_true', default=None, help='启用差分隐私')
    parser.add_argument('--enable-kd', action='store_true', default=None, help='启用知识蒸馏')
    parser.add_argument('--num-rounds', type=int, default=5, help='参与轮次数')
    parser.add_argument('--interactive', action='store_true', help='交互模式')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("联邦学习情感分析系统 - 客户端")
    print("=" * 60)
    print()
    
    config = load_config()
    
    client_id = args.client_id if args.client_id else f"client_{uuid.uuid4().hex[:8]}"
    
    server_config = config.get('server', {})
    server_host = server_config.get('host', '127.0.0.1')
    server_port = server_config.get('port', 5000)
    server_url = args.server if args.server else f"http://{server_host}:{server_port}"
    
    training_config = config.get('training', {})
    local_epochs = args.epochs if args.epochs else training_config.get('local_epochs', 5)
    
    dp_config = config.get('differential_privacy', {})
    kd_config = config.get('knowledge_distillation', {})
    
    enable_dp = args.enable_dp if args.enable_dp is not None else dp_config.get('enabled', True)
    enable_kd = args.enable_kd if args.enable_kd is not None else kd_config.get('enabled', True)
    
    print(f"客户端配置:")
    print(f"  - 客户端ID: {client_id}")
    print(f"  - 服务器地址: {server_url}")
    print(f"  - 本地数据量: {args.data_size}")
    print(f"  - 本地训练轮次: {local_epochs}")
    print(f"  - 差分隐私: {'启用' if enable_dp else '禁用'}")
    print(f"  - 知识蒸馏: {'启用' if enable_kd else '禁用'}")
    print()
    
    if not enable_dp:
        config['differential_privacy']['enabled'] = False
    if not enable_kd:
        config['knowledge_distillation']['enabled'] = False
    
    print(f"正在生成本地模拟数据 ({args.data_size} 条)...")
    texts, labels = generate_sample_data(num_samples=args.data_size, num_classes=3)
    dataset = SentimentDataset(texts, labels)
    dataloader = create_dataloaders(dataset, batch_size=training_config.get('batch_size', 32))
    
    print(f"数据生成完成: {len(dataset)} 条样本")
    print(f"词汇表大小: {len(dataset.vocab)}")
    print()
    
    client = FederatedClient(client_id=client_id, config=config, server_url=server_url)
    
    print(f"正在连接服务器: {server_url}")
    if not client.register():
        print("错误: 无法连接到服务器")
        return
    
    print(f"客户端 {client_id} 注册成功!")
    print()
    
    if args.interactive:
        run_interactive_mode(client, dataloader, dataset, args.num_rounds)
    else:
        run_auto_mode(client, dataloader, dataset, args.num_rounds)
    
    client.close()
    print()
    print("=" * 60)
    print("客户端已断开连接")
    print("=" * 60)


def run_auto_mode(client, dataloader, dataset, num_rounds):
    print(f"开始自动模式，参与 {num_rounds} 轮训练...")
    print()
    
    for round_num in range(num_rounds):
        print(f"\n{'='*50}")
        print(f"第 {round_num + 1}/{num_rounds} 轮")
        print(f"{'='*50}")
        
        print(f"获取全局模型...")
        result = client.participate_in_round(dataloader, dataset.vocab)
        
        if result and result.get('success'):
            print(f"本轮训练完成!")
            summary = client.get_training_summary()
            if summary.get('training_history'):
                latest = summary['training_history'][-1]
                print(f"  - 最终准确率: {latest.get('final_accuracy', 0):.4f}")
                print(f"  - 最终损失: {latest.get('final_loss', 0):.4f}")
            
            if summary.get('privacy_consumption'):
                latest_privacy = summary['privacy_consumption'][-1]
                print(f"  - 隐私消耗 ε: {latest_privacy.get('epsilon', 0):.6f}")
        else:
            print(f"本轮训练失败!")
            break
    
    print()
    print(f"\n{'='*50}")
    print("训练总结")
    print(f"{'='*50}")
    summary = client.get_training_summary()
    print(f"参与轮次: {len(summary.get('training_history', []))}")
    
    if summary.get('privacy_summary'):
        privacy = summary['privacy_summary']
        print(f"总隐私消耗 ε: {privacy.get('total_epsilon_used', 0):.6f}")
        print(f"剩余隐私预算 ε: {privacy.get('remaining_epsilon', 0):.6f}")


def run_interactive_mode(client, dataloader, dataset, num_rounds):
    print(f"\n进入交互模式")
    print(f"可用命令:")
    print(f"  train   - 执行一轮训练")
    print(f"  status - 显示当前状态")
    print(f"  summary - 显示训练总结")
    print(f"  quit   - 退出")
    print()
    
    while True:
        try:
            cmd = input("\n请输入命令: ").strip().lower()
            
            if cmd == 'train' or cmd == 't':
                print(f"开始一轮训练...")
                result = client.participate_in_round(dataloader, dataset.vocab)
                
                if result and result.get('success'):
                    print(f"训练完成!")
                    summary = client.get_training_summary()
                    if summary.get('training_history'):
                        latest = summary['training_history'][-1]
                        print(f"  - 准确率: {latest.get('final_accuracy', 0):.4f}")
                        print(f"  - 损失: {latest.get('final_loss', 0):.4f}")
                else:
                    print(f"训练失败!")
            
            elif cmd == 'status' or cmd == 's':
                info = client.get_client_info()
                print(f"\n客户端状态:")
                print(f"  - 客户端ID: {info.get('client_id')}")
                print(f"  - 已注册: {'是' if info.get('is_registered') else '否'}")
                print(f"  - 当前轮次: {info.get('current_round')}")
                print(f"  - 服务器地址: {info.get('server_url')}")
                
                summary = client.get_training_summary()
                if summary.get('privacy_summary'):
                    privacy = summary['privacy_summary']
                    print(f"  - 隐私消耗 ε: {privacy.get('total_epsilon_used', 0):.6f}")
                    print(f"  - 剩余预算 ε: {privacy.get('remaining_epsilon', 0):.6f}")
            
            elif cmd == 'summary' or cmd == 'sum':
                summary = client.get_training_summary()
                print(f"\n训练总结:")
                print(f"  - 参与轮次: {len(summary.get('training_history', []))}")
                
                if summary.get('training_history'):
                    for i, record in enumerate(summary['training_history']):
                        print(f"  第 {i+1} 轮:")
                        print(f"    - 准确率: {record.get('final_accuracy', 0):.4f}")
                        print(f"    - 损失: {record.get('final_loss', 0):.4f}")
            
            elif cmd == 'quit' or cmd == 'q' or cmd == 'exit':
                print(f"退出交互模式")
                break
            
            else:
                print(f"未知命令: {cmd}")
                print(f"可用命令: train, status, summary, quit")
        
        except KeyboardInterrupt:
            print(f"\n检测到中断，退出")
            break
        
        except Exception as e:
            print(f"错误: {e}")


if __name__ == '__main__':
    main()
