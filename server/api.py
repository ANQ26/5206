from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
import torch
import sys
import os
import traceback
from datetime import datetime
from typing import Dict, Any, Optional
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.server import FederatedServer
from common.config import load_config
from common.utils import setup_logger


app = Flask(__name__)
CORS(app)

federated_server: Optional[FederatedServer] = None
server_lock = threading.RLock()
logger: Optional[logging.Logger] = None


def init_server(config: Dict[str, Any] = None):
    global federated_server, logger
    
    logger = setup_logger("server_api")
    
    if federated_server is None:
        if config is None:
            config = load_config()
        federated_server = FederatedServer(config)
        federated_server.start()
        
        logger.info("Federated Server initialized and started")


def _deserialize_tensor_dict(tensor_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    result = {}
    for key, value in tensor_dict.items():
        try:
            result[key] = torch.tensor(value)
        except Exception as e:
            logger.warning(f"Failed to deserialize tensor for key '{key}': {e}")
            raise
    return result


def _deserialize_model_updates(model_updates_data: Dict[str, Any]) -> Dict[str, Any]:
    result = {}
    
    for key, value in model_updates_data.items():
        if isinstance(value, dict) and all(isinstance(v, (list, int, float)) for v in value.values()):
            try:
                result[key] = _deserialize_tensor_dict(value)
            except:
                result[key] = value
        else:
            result[key] = value
    
    return result


@app.errorhandler(Exception)
def handle_exception(e):
    if logger:
        logger.error(f"Unhandled exception: {e}", exc_info=True)
    
    return jsonify({
        'success': False,
        'message': str(e),
        'error_type': type(e).__name__
    }), 500


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'server_initialized': federated_server is not None
    })


@app.route('/api/status', methods=['GET'])
def get_status():
    global federated_server, logger
    
    if federated_server is None:
        if logger:
            logger.warning("Status request: Server not initialized")
        return jsonify({'error': 'Server not initialized'}), 500
    
    try:
        status = federated_server.get_server_status()
        if logger:
            logger.debug(f"Status request: {status}")
        return jsonify(status)
    except Exception as e:
        if logger:
            logger.error(f"Error getting status: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/register', methods=['POST'])
def register_client():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        data = request.get_json()
        if not data:
            if logger:
                logger.warning("Register request: No data provided")
            return jsonify({'success': False, 'message': 'No data provided'}), 400
        
        client_id = data.get('client_id')
        if not client_id:
            if logger:
                logger.warning("Register request: Client ID required")
            return jsonify({'success': False, 'message': 'Client ID required'}), 400
        
        client_info = data
        
        with server_lock:
            success = federated_server.register_client(client_id, client_info)
        
        if success:
            if logger:
                logger.info(f"Client registered: {client_id}")
            return jsonify({'success': True, 'message': f'Client {client_id} registered'})
        else:
            if logger:
                logger.warning(f"Client already registered: {client_id}")
            return jsonify({'success': False, 'message': f'Client {client_id} already registered'}), 409
            
    except Exception as e:
        if logger:
            logger.error(f"Error during client registration: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/unregister', methods=['POST'])
def unregister_client():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'message': 'No data provided'}), 400
        
        client_id = data.get('client_id')
        if not client_id:
            return jsonify({'success': False, 'message': 'Client ID required'}), 400
        
        with server_lock:
            success = federated_server.unregister_client(client_id)
        
        if success:
            if logger:
                logger.info(f"Client unregistered: {client_id}")
            return jsonify({'success': True, 'message': f'Client {client_id} unregistered'})
        else:
            if logger:
                logger.warning(f"Client not found for unregistration: {client_id}")
            return jsonify({'success': False, 'message': f'Client {client_id} not found'}), 404
            
    except Exception as e:
        if logger:
            logger.error(f"Error during client unregistration: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/global_model', methods=['GET'])
def get_global_model():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        client_id = request.args.get('client_id')
        
        if logger:
            logger.debug(f"Global model request from client: {client_id}")
        
        with server_lock:
            model_state = federated_server.get_global_model_state()
            current_round = federated_server.current_round
        
        serializable_state = {}
        for key, value in model_state.items():
            serializable_state[key] = value.cpu().numpy().tolist()
        
        if logger:
            logger.debug(f"Global model sent: {len(serializable_state)} parameters, round {current_round}")
        
        return jsonify({
            'success': True,
            'model_state': serializable_state,
            'round': current_round
        })
        
    except Exception as e:
        if logger:
            logger.error(f"Error sending global model: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/upload_update', methods=['POST'])
def upload_update():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        data = request.get_json()
        if not data:
            if logger:
                logger.warning("Upload update: No data provided")
            return jsonify({'success': False, 'message': 'No data provided'}), 400
        
        client_id = data.get('client_id')
        if not client_id:
            return jsonify({'success': False, 'message': 'Client ID required'}), 400
        
        model_updates_data = data.get('model_updates')
        model_update_legacy = data.get('model_update')
        
        if model_updates_data is None and model_update_legacy is None:
            if logger:
                logger.warning(f"Upload update from {client_id}: No model update provided")
            return jsonify({'success': False, 'message': 'Model update required'}), 400
        
        if model_updates_data is not None:
            model_updates = _deserialize_model_updates(model_updates_data)
            if logger:
                logger.info(f"Processing new format model_updates from {client_id}")
        else:
            model_update = _deserialize_tensor_dict(model_update_legacy)
            model_updates = {
                'model_update': model_update,
                'teacher_update': model_update,
                'update_type': 'legacy'
            }
            if logger:
                logger.info(f"Processing legacy format model_update from {client_id}")
        
        metrics = data.get('metrics', {})
        privacy_consumption = data.get('privacy_consumption', {})
        resource_stats = data.get('resource_stats', None)
        
        if logger:
            logger.info(f"Receiving update from {client_id}: "
                       f"accuracy={metrics.get('final_accuracy', 'N/A')}, "
                       f"epsilon={privacy_consumption.get('epsilon', 0):.6f}")
        
        with server_lock:
            success = federated_server.receive_client_update(
                client_id, 
                model_updates, 
                metrics, 
                privacy_consumption,
                resource_stats
            )
        
        if success:
            with server_lock:
                current_round = federated_server.current_round
            
            if logger:
                logger.info(f"Update received successfully from {client_id}, round {current_round}")
            
            return jsonify({
                'success': True, 
                'message': f'Update from client {client_id} received',
                'round': current_round
            })
        else:
            if logger:
                logger.warning(f"Failed to receive update from {client_id}: Client not registered")
            return jsonify({'success': False, 'message': 'Client not registered'}), 404
            
    except Exception as e:
        if logger:
            logger.error(f"Error receiving update: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/aggregate', methods=['POST'])
def trigger_aggregation():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        if logger:
            logger.info("Aggregation trigger requested")
        
        with server_lock:
            success = federated_server.aggregate_updates()
            new_round = federated_server.current_round
        
        if success:
            if logger:
                logger.info(f"Aggregation completed successfully, new round: {new_round}")
            return jsonify({
                'success': True,
                'message': 'Aggregation completed',
                'new_round': new_round
            })
        else:
            if logger:
                logger.warning("Aggregation failed: Not enough clients")
            return jsonify({'success': False, 'message': 'Not enough clients for aggregation'}), 400
            
    except Exception as e:
        if logger:
            logger.error(f"Error during aggregation: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        latest_only = request.args.get('latest', 'true').lower() == 'true'
        
        with server_lock:
            if latest_only:
                metrics = federated_server.get_latest_metrics()
            else:
                metrics = federated_server.get_all_metrics()
        
        return jsonify({'success': True, 'metrics': metrics})
        
    except Exception as e:
        if logger:
            logger.error(f"Error getting metrics: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/privacy_budget', methods=['GET'])
def get_privacy_budget():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        with server_lock:
            summary = federated_server.get_privacy_budget_summary()
        
        return jsonify({'success': True, 'privacy_budget': summary})
        
    except Exception as e:
        if logger:
            logger.error(f"Error getting privacy budget: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/aggregation_quality', methods=['GET'])
def get_aggregation_quality():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        with server_lock:
            quality = federated_server.aggregator.get_aggregation_quality()
            convergence = federated_server.aggregator.get_convergence_metrics()
        
        return jsonify({
            'success': True,
            'aggregation_quality': quality,
            'convergence_metrics': convergence
        })
        
    except Exception as e:
        if logger:
            logger.error(f"Error getting aggregation quality: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/student_models', methods=['GET'])
def get_student_models():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        with server_lock:
            student_models = federated_server.get_student_models()
        
        return jsonify({
            'success': True,
            'student_models': student_models,
            'count': len(student_models)
        })
        
    except Exception as e:
        if logger:
            logger.error(f"Error getting student models: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/start_round', methods=['POST'])
def start_round():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        with server_lock:
            can_start = federated_server.can_start_round()
            ready_clients = federated_server.get_ready_clients()
            current_round = federated_server.current_round
            min_clients = federated_server.min_clients
        
        if can_start:
            return jsonify({
                'success': True,
                'message': 'Round can start',
                'ready_clients': ready_clients,
                'round': current_round
            })
        else:
            return jsonify({
                'success': False,
                'message': f'Not enough clients. Need {min_clients}, have {len(ready_clients)}',
                'ready_clients': ready_clients
            }), 400
            
    except Exception as e:
        if logger:
            logger.error(f"Error checking start round: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/reset', methods=['POST'])
def reset_server():
    global federated_server, logger
    
    if federated_server is None:
        return jsonify({'success': False, 'message': 'Server not initialized'}), 500
    
    try:
        if logger:
            logger.warning("Server reset requested")
        
        with server_lock:
            federated_server.reset()
        
        if logger:
            logger.info("Server reset completed")
        
        return jsonify({'success': True, 'message': 'Server reset successfully'})
        
    except Exception as e:
        if logger:
            logger.error(f"Error during server reset: {e}", exc_info=True)
        return jsonify({'success': False, 'message': str(e)}), 500


if __name__ == '__main__':
    config = load_config()
    init_server(config)
    
    server_config = config.get('server', {})
    host = server_config.get('host', '127.0.0.1')
    port = server_config.get('port', 5000)
    
    if logger:
        logger.info(f"Starting Federated Learning Server API on {host}:{port}")
    
    print(f"Starting Federated Learning Server API on {host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
