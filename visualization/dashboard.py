from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import requests
import json
import sys
import os
from datetime import datetime
from typing import Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config import load_config


def create_dashboard_app(server_url: str = "http://127.0.0.1:5000"):
    app = Flask(__name__, 
                template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
                static_folder=os.path.join(os.path.dirname(__file__), 'static'))
    CORS(app)
    
    app.config['SERVER_URL'] = server_url

    def fetch_api(endpoint: str, params: Dict = None) -> Optional[Dict]:
        try:
            url = f"{server_url}{endpoint}"
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                return response.json()
            return None
        except Exception as e:
            print(f"API fetch error: {e}")
            return None

    @app.route('/')
    def index():
        return render_template('index.html')

    @app.route('/api/dashboard/status')
    def get_dashboard_status():
        server_status = fetch_api('/api/status')
        privacy_budget = fetch_api('/api/privacy_budget')
        aggregation_quality = fetch_api('/api/aggregation_quality')
        
        return jsonify({
            'server_status': server_status or {'error': 'Server not reachable'},
            'privacy_budget': privacy_budget or {'error': 'Server not reachable'},
            'aggregation_quality': aggregation_quality or {'error': 'Server not reachable'},
            'timestamp': datetime.now().isoformat()
        })

    @app.route('/api/dashboard/metrics')
    def get_dashboard_metrics():
        latest = request.args.get('latest', 'true').lower() == 'true'
        
        metrics = fetch_api('/api/metrics', {'latest': 'false' if not latest else 'true'})
        
        if metrics and metrics.get('success'):
            return jsonify(metrics)
        return jsonify({'success': False, 'error': 'Failed to fetch metrics'})

    @app.route('/api/dashboard/clients')
    def get_clients_info():
        server_status = fetch_api('/api/status')
        privacy_budget = fetch_api('/api/privacy_budget')
        
        clients_info = {}
        
        if server_status and 'clients' in server_status:
            for client_id, client_data in server_status['clients'].items():
                clients_info[client_id] = {
                    'info': client_data.get('info', {}),
                    'registered_at': client_data.get('registered_at'),
                    'last_update': client_data.get('last_update')
                }
        
        if privacy_budget and 'client_budgets' in privacy_budget:
            for client_id, budget in privacy_budget['client_budgets'].items():
                if client_id in clients_info:
                    clients_info[client_id]['privacy_budget'] = budget
        
        return jsonify({
            'success': True,
            'clients': clients_info,
            'total_clients': len(clients_info)
        })

    @app.route('/api/dashboard/charts/accuracy')
    def get_accuracy_chart():
        metrics = fetch_api('/api/metrics', {'latest': 'false'})
        
        if not metrics or not metrics.get('success'):
            return jsonify({'success': False, 'error': 'No metrics available'})
        
        all_metrics = metrics.get('metrics', [])
        if isinstance(all_metrics, dict):
            all_metrics = [all_metrics]
        
        chart_data = {
            'rounds': [],
            'client_accuracies': {},
            'average_accuracy': []
        }
        
        for round_data in all_metrics:
            round_num = round_data.get('round', 0)
            chart_data['rounds'].append(round_num)
            
            client_metrics = round_data.get('client_metrics', {})
            round_accuracies = []
            
            for client_id, metrics_data in client_metrics.items():
                if client_id not in chart_data['client_accuracies']:
                    chart_data['client_accuracies'][client_id] = []
                
                accuracy = metrics_data.get('final_accuracy', 0)
                chart_data['client_accuracies'][client_id].append(accuracy)
                round_accuracies.append(accuracy)
            
            if round_accuracies:
                avg_acc = sum(round_accuracies) / len(round_accuracies)
                chart_data['average_accuracy'].append(avg_acc)
        
        return jsonify({'success': True, 'data': chart_data})

    @app.route('/api/dashboard/charts/privacy')
    def get_privacy_chart():
        metrics = fetch_api('/api/metrics', {'latest': 'false'})
        privacy_budget = fetch_api('/api/privacy_budget')
        
        if not metrics or not metrics.get('success'):
            return jsonify({'success': False, 'error': 'No metrics available'})
        
        all_metrics = metrics.get('metrics', [])
        if isinstance(all_metrics, dict):
            all_metrics = [all_metrics]
        
        chart_data = {
            'rounds': [],
            'client_epsilon_used': {},
            'remaining_epsilon': {}
        }
        
        for round_data in all_metrics:
            round_num = round_data.get('round', 0)
            chart_data['rounds'].append(round_num)
            
            privacy_data = round_data.get('privacy_budgets', {})
            
            for client_id, budget in privacy_data.items():
                if client_id not in chart_data['client_epsilon_used']:
                    chart_data['client_epsilon_used'][client_id] = []
                
                used = budget.get('used_epsilon', 0)
                chart_data['client_epsilon_used'][client_id].append(used)
        
        if privacy_budget and privacy_budget.get('success'):
            client_budgets = privacy_budget.get('client_budgets', {})
            for client_id, budget in client_budgets.items():
                chart_data['remaining_epsilon'][client_id] = {
                    'initial': budget.get('initial_epsilon', 0),
                    'used': budget.get('used_epsilon', 0),
                    'remaining': budget.get('remaining_epsilon', 0)
                }
        
        return jsonify({'success': True, 'data': chart_data})

    @app.route('/api/dashboard/charts/aggregation')
    def get_aggregation_chart():
        aggregation_quality = fetch_api('/api/aggregation_quality')
        
        if not aggregation_quality or not aggregation_quality.get('success'):
            return jsonify({'success': False, 'error': 'No aggregation data available'})
        
        quality = aggregation_quality.get('aggregation_quality', {})
        convergence = aggregation_quality.get('convergence_metrics', {})
        
        chart_data = {
            'current_quality': quality,
            'similarity_history': convergence.get('similarity_history', [])
        }
        
        return jsonify({'success': True, 'data': chart_data})

    @app.route('/api/dashboard/overview')
    def get_overview():
        server_status = fetch_api('/api/status')
        privacy_budget = fetch_api('/api/privacy_budget')
        aggregation_quality = fetch_api('/api/aggregation_quality')
        metrics = fetch_api('/api/metrics', {'latest': 'true'})
        
        overview = {
            'server_status': {
                'is_running': False,
                'current_round': 0,
                'num_clients': 0,
                'min_clients_required': 0
            },
            'privacy_status': {
                'total_clients': 0,
                'average_used_epsilon': 0.0
            },
            'aggregation_status': {
                'status': 'no_aggregations',
                'update_similarity': 0.0
            },
            'latest_metrics': None
        }
        
        if server_status:
            overview['server_status'] = {
                'is_running': server_status.get('is_running', False),
                'current_round': server_status.get('current_round', 0),
                'num_clients': server_status.get('num_clients', 0),
                'min_clients_required': server_status.get('min_clients_required', 0),
                'aggregation_strategy': server_status.get('aggregation_strategy', 'fedavg')
            }
        
        if privacy_budget and privacy_budget.get('success'):
            budget_data = privacy_budget.get('privacy_budget', {})
            overview['privacy_status'] = {
                'total_clients': budget_data.get('total_clients', 0),
                'average_used_epsilon': budget_data.get('average_used_epsilon', 0.0)
            }
        
        if aggregation_quality and aggregation_quality.get('success'):
            quality = aggregation_quality.get('aggregation_quality', {})
            overview['aggregation_status'] = quality
        
        if metrics and metrics.get('success'):
            overview['latest_metrics'] = metrics.get('metrics')
        
        return jsonify({'success': True, 'overview': overview})

    return app


if __name__ == '__main__':
    config = load_config()
    server_config = config.get('server', {})
    server_url = f"http://{server_config.get('host', '127.0.0.1')}:{server_config.get('port', 5000)}"
    
    app = create_dashboard_app(server_url)
    
    print(f"Starting Dashboard on http://127.0.0.1:8080")
    print(f"Connecting to Federated Server at {server_url}")
    app.run(host='0.0.0.0', port=8080, debug=False, threaded=True)
