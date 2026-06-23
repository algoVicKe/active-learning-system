"""
Performance Monitoring - IEEE 730 Compliant
"""

import json
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)

class PerformanceMonitor:
    """Track and monitor performance metrics"""
    
    def __init__(self, metrics_file: str = "logs/metrics.json"):
        self.metrics_file = Path(metrics_file)
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        self.history = self._load_history()
    
    def _load_history(self) -> List[Dict]:
        if self.metrics_file.exists():
            with open(self.metrics_file, 'r') as f:
                return json.load(f)
        return []
    
    def record(self, metrics: Dict[str, Any]) -> None:
        metrics['timestamp'] = datetime.utcnow().isoformat()
        self.history.append(metrics)
        self._save()
        logger.info(f"Metrics recorded")
    
    def _save(self) -> None:
        with open(self.metrics_file, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def get_recent(self, n: int = 10) -> pd.DataFrame:
        if not self.history:
            return pd.DataFrame()
        return pd.DataFrame(self.history[-n:])
    
    def calculate_roi(self) -> Dict[str, float]:
        if len(self.history) < 2:
            return {'roi': 0.0, 'message': 'Insufficient data'}
        
        df = pd.DataFrame(self.history)
        
        initial_acc = df['accuracy'].iloc[0]
        current_acc = df['accuracy'].iloc[-1]
        improvement = current_acc - initial_acc
        
        total_cost = df['total_cost'].iloc[-1] if 'total_cost' in df else 0
        
        return {
            'accuracy_improvement': float(improvement),
            'total_cost': float(total_cost),
            'roi': float((improvement / (total_cost + 0.01)) * 100)
        }
