from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
import torch
import copy
import sys
import os
from datetime import datetime
from typing import Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.server import FederatedServer
from common.config import load_config


app = Flask(__name__)
CORS(app)

federated_server = None
server_lock = threading.Lock()


def init_server(config: Dict[str, Any] = None):
    global federated_server
    if federated_server is None:
        if config is None:
            config = load_config()
        federated_server = FederatedServer(config)
        federated_server.start()


@app.route('/api/status', methods=['GET'])
def get_status():
    global federated_server
    if federated_server is None:
        return jsonify({'error': 'Server not initialized'}), 500
    
    status = federated_server.get_server_status()
    return jsonify(status)


@app.route('/api/register', methods=['POST'])
def register_client():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'message': 'No data provided'}), 400
    
    client_id = data.get('client_id')
    if not client_id:
        return jsonify({'success': False, 'message': 'Client ID required'}), 400
    
    client_info = data
    with server_lock:
        success = federated_server.register_client(client_id, client_info)
    
    if success:
        return jsonify({'success': True, 'message': f'Client {client_id} registered'})
    else:
        return jsonify({'success': False, 'message': f'Client {client_id} already registered'}), 409


@app.route('/api/unregister', methods=['POST'])
def unregister_client():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'message': 'No data provided'}), 400
    
    client_id = data.get('client_id')
    if not client_id:
        return jsonify({'success': False, 'message': 'Client ID required'}), 400
    
    with server_lock:
        success = federated_server.unregister_client(client_id)
    
    if success:
        return jsonify({'success': True, 'message': f'Client {client_id} unregistered'})
    else:
        return jsonify({'success': False, 'message': f'Client {client_id} not found'}), 404


@app.route('/api/global_model', methods=['GET'])
def get_global_model():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    client_id = request.args.get('client_id')
    
    with server_lock:
        model_state = federated_server.get_global_model_state()
    
    serializable_state = {}
    for key, value in model_state.items():
        serializable_state[key] = value.cpu().numpy().tolist()
    
    return jsonify({
        'success': True,
        'model_state': serializable_state,
        'round': federated_server.current_round
    })


@app.route('/api/upload_update', methods=['POST'])
def upload_update():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    data = request.get_json()
    if not data:
        return jsonify({'success': False, 'message': 'No data provided'}), 400
    
    client_id = data.get('client_id')
    if not client_id:
        return jsonify({'success': False, 'message': 'Client ID required'}), 400
    
    model_update_data = data.get('model_update')
    if not model_update_data:
        return jsonify({'success': False, 'message': 'Model update required'}), 400
    
    model_update = {}
    for key, value in model_update_data.items():
        model_update[key] = torch.tensor(value)
    
    metrics = data.get('metrics', {})
    privacy_consumption = data.get('privacy_consumption', {})
    
    with server_lock:
        success = federated_server.receive_client_update(
            client_id, 
            model_update, 
            metrics, 
            privacy_consumption
        )
    
    if success:
        return jsonify({
            'success': True, 
            'message': f'Update from client {client_id} received',
            'round': federated_server.current_round
        })
    else:
        return jsonify({'success': False, 'message': 'Client not registered'}), 404


@app.route('/api/aggregate', methods=['POST'])
def trigger_aggregation():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    with server_lock:
        success = federated_server.aggregate_updates()
    
    if success:
        return jsonify({
            'success': True,
            'message': 'Aggregation completed',
            'new_round': federated_server.current_round
        })
    else:
        return jsonify({'success': False, 'message': 'Not enough clients for aggregation'}), 400


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    latest_only = request.args.get('latest', 'true').lower() == 'true'
    
    with server_lock:
        if latest_only:
            metrics = federated_server.get_latest_metrics()
        else:
            metrics = federated_server.get_all_metrics()
    
    return jsonify({'success': True, 'metrics': metrics})


@app.route('/api/privacy_budget', methods=['GET'])
def get_privacy_budget():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    with server_lock:
        summary = federated_server.get_privacy_budget_summary()
    
    return jsonify({'success': True, 'privacy_budget': summary})


@app.route('/api/aggregation_quality', methods=['GET'])
def get_aggregation_quality():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    with server_lock:
        quality = federated_server.aggregator.get_aggregation_quality()
        convergence = federated_server.aggregator.get_convergence_metrics()
    
    return jsonify({
        'success': True,
        'aggregation_quality': quality,
        'convergence_metrics': convergence
    })


@app.route('/api/start_round', methods=['POST'])
def start_round():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    with server_lock:
        can_start = federated_server.can_start_round()
        ready_clients = federated_server.get_ready_clients()
    
    if can_start:
        return jsonify({
            'success': True,
            'message': 'Round can start',
            'ready_clients': ready_clients,
            'round': federated_server.current_round
        })
    else:
        return jsonify({
            'success': False,
            'message': f'Not enough clients. Need {federated_server.min_clients}, have {len(ready_clients)}',
            'ready_clients': ready_clients
        }), 400


@app.route('/api/reset', methods=['POST'])
def reset_server():
    global federated_server
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    with server_lock:
        federated_server.reset()
    
    return jsonify({'success': True, 'message': 'Server reset successfully'})


if __name__ == '__main__':
    config = load_config()
    init_server(config)
    
    server_config = config.get('server', {})
    host = server_config.get('host', '127.0.0.1')
    port = server_config.get('port', 5000)
    
    print(f"Starting Federated Learning Server API on {host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
