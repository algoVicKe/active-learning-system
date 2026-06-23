"""
Active Learning Core - 7-Stage Lifecycle Implementation
IEEE 12207-2017 Software Life Cycle Processes
"""

import numpy as np
from typing import Tuple, List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import logging
import pickle
from pathlib import Path
import json

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

logger = logging.getLogger(__name__)

@dataclass
class ActiveLearningConfig:
    """Configuration for Active Learning - IEEE 730 Compliant"""
    batch_size: int = 100
    uncertainty_threshold: float = 0.45
    max_iterations: int = 50
    min_labeled_samples: int = 500
    random_sampling_ratio: float = 0.1
    model_type: str = "random_forest"
    random_state: int = 42

@dataclass
class IterationMetrics:
    """Metrics for each active learning iteration"""
    iteration: int
    timestamp: datetime
    samples_labeled: int
    total_labeled: int
    accuracy_before: float
    accuracy_after: float
    uncertainty_mean: float
    cost_incurred: float

class ActiveLearner:
    """
    Active Learning Core Implementation
    Implements the 7-stage lifecycle
    """
    
    def __init__(self, config: ActiveLearningConfig):
        self.config = config
        self.model = None
        self.X_labeled = None
        self.y_labeled = None
        self.iteration_history: List[IterationMetrics] = []
        self.iteration_count = 0
        self._initialize_metrics()
        
    def _initialize_metrics(self):
        """Initialize tracking metrics"""
        self.metrics = {
            'total_labeled': 0,
            'current_accuracy': 0.0,
            'total_cost': 0.0,
            'start_time': datetime.utcnow()
        }
    
    # ============ STAGE 1: Bootstrap ============
    
    def bootstrap_initial_model(self, X_labeled: np.ndarray, 
                                y_labeled: np.ndarray) -> 'ActiveLearner':
        """
        Stage 1: Initial Bootstrap
        Train initial model with randomly labeled samples
        """
        logger.info("Stage 1: Initial Bootstrap")
        
        if len(X_labeled) < self.config.min_labeled_samples:
            raise ValueError(
                f"Need at least {self.config.min_labeled_samples} labeled samples. "
                f"Got {len(X_labeled)}"
            )
        
        self.X_labeled = X_labeled
        self.y_labeled = y_labeled
        self.metrics['total_labeled'] = len(X_labeled)
        
        self.model = self._create_model()
        self.model.fit(X_labeled, y_labeled)
        
        accuracy = accuracy_score(y_labeled, self.model.predict(X_labeled))
        self.metrics['current_accuracy'] = accuracy
        
        logger.info(f"Bootstrap complete. Model accuracy: {accuracy:.4f}")
        logger.info(f"Labeled samples: {len(X_labeled)}")
        
        return self
    
    # ============ STAGE 2: Prediction ============
    
    def predict_and_measure_uncertainty(self, X_unlabeled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stage 2: Production Prediction
        Make predictions and measure uncertainty
        """
        logger.info("Stage 2: Production Prediction")
        
        if self.model is None:
            raise RuntimeError("Model not initialized. Run bootstrap first.")
        
        predictions = self.model.predict(X_unlabeled)
        uncertainty_scores = self._calculate_uncertainty(X_unlabeled)
        
        self.metrics['uncertainty_mean'] = float(np.mean(uncertainty_scores))
        
        logger.info(f"Predicted {len(X_unlabeled)} samples. "
                   f"Mean uncertainty: {self.metrics['uncertainty_mean']:.4f}")
        
        return predictions, uncertainty_scores
    
    # ============ STAGE 3: Candidate Collection ============
    
    def select_candidates(self, X_unlabeled: np.ndarray,
                         uncertainty_scores: np.ndarray) -> np.ndarray:
        """
        Stage 3: Candidate Collection
        Select most informative samples for labeling
        """
        logger.info("Stage 3: Candidate Collection")
        
        n_samples = len(X_unlabeled)
        n_uncertain = int(self.config.batch_size * (1 - self.config.random_sampling_ratio))
        n_random = self.config.batch_size - n_uncertain
        
        uncertain_indices = np.argsort(-uncertainty_scores)[:n_uncertain]
        
        remaining = [i for i in range(n_samples) if i not in uncertain_indices]
        n_random = min(n_random, len(remaining))
        random_indices = np.random.choice(remaining, size=n_random, replace=False) if n_random > 0 else []
        
        selected_indices = np.concatenate([uncertain_indices, random_indices])
        candidates = X_unlabeled[selected_indices]
        
        logger.info(f"Selected {len(candidates)} candidates "
                   f"({n_uncertain} uncertain, {n_random} random)")
        
        return candidates
    
    # ============ STAGE 4: Labeling ============
    
    def label_candidates(self, candidates: np.ndarray,
                        labeling_function: Callable) -> Tuple[np.ndarray, np.ndarray]:
        """
        Stage 4: Human Labeling Event
        Get labels for selected candidates
        """
        logger.info("Stage 4: Human Labeling Event")
        
        labels = labeling_function(candidates)
        
        if self.X_labeled is None:
            self.X_labeled = candidates
            self.y_labeled = labels
        else:
            self.X_labeled = np.vstack([self.X_labeled, candidates])
            self.y_labeled = np.hstack([self.y_labeled, labels])
        
        self.metrics['total_labeled'] = len(self.X_labeled)
        
        cost = len(candidates) * 0.50
        self.metrics['total_cost'] += cost
        
        logger.info(f"Labeled {len(candidates)} samples. "
                   f"Total labeled: {self.metrics['total_labeled']}. "
                   f"Cost: ${cost:.2f}")
        
        return candidates, labels
    
    # ============ STAGE 5: Dataset Update ============
    
    def update_dataset(self) -> Dict[str, Any]:
        """Stage 5: Dataset Update"""
        logger.info("Stage 5: Dataset Update")
        
        version = f"dataset_v{self.iteration_count + 1}_{datetime.utcnow().strftime('%Y%m%d')}"
        
        dataset_info = {
            'version': version,
            'n_samples': len(self.X_labeled),
            'n_features': self.X_labeled.shape[1] if self.X_labeled.ndim > 1 else 1,
            'class_distribution': np.bincount(self.y_labeled.astype(int)).tolist(),
            'timestamp': datetime.utcnow().isoformat()
        }
        
        logger.info(f"Dataset updated. Version: {version}, Samples: {len(self.X_labeled)}")
        
        return dataset_info
    
    # ============ STAGE 6: Retraining ============
    
    def retrain(self) -> Dict[str, Any]:
        """Stage 6: Retraining Trigger"""
        logger.info("Stage 6: Retraining")
        
        if self.X_labeled is None or self.y_labeled is None:
            raise RuntimeError("No labeled data available")
        
        accuracy_before = self.metrics['current_accuracy']
        
        self.model.fit(self.X_labeled, self.y_labeled)
        
        accuracy_after = accuracy_score(self.y_labeled, self.model.predict(self.X_labeled))
        self.metrics['current_accuracy'] = accuracy_after
        
        self.iteration_count += 1
        
        logger.info(f"Model retrained. Version: v{self.iteration_count}. "
                   f"Accuracy: {accuracy_before:.4f} -> {accuracy_after:.4f}")
        
        return {
            'version': self.iteration_count,
            'accuracy_before': accuracy_before,
            'accuracy_after': accuracy_after,
            'improvement': accuracy_after - accuracy_before
        }
    
    # ============ STAGE 7: Deployment ============
    
    def deploy_model(self, model_path: str) -> bool:
        """Stage 7: New Model Deployment"""
        logger.info("Stage 7: New Model Deployment")
        
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'version': self.iteration_count,
                'accuracy': self.metrics['current_accuracy'],
                'labeled_samples': self.metrics['total_labeled'],
                'timestamp': datetime.utcnow().isoformat()
            }, f)
        
        logger.info(f"Model deployed: {path}")
        return True
    
    # ============ Helper Methods ============
    
    def _create_model(self):
        """Create model based on configuration"""
        if self.config.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                random_state=self.config.random_state
            )
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")
    
    def _calculate_uncertainty(self, X: np.ndarray) -> np.ndarray:
        """Calculate uncertainty using entropy"""
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("Model must support predict_proba")
        
        probabilities = self.model.predict_proba(X)
        uncertainty = -np.sum(probabilities * np.log(probabilities + 1e-10), axis=1)
        return uncertainty
    
    def get_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        return {
            'iteration': self.iteration_count,
            'labeled_samples': self.metrics['total_labeled'],
            'accuracy': self.metrics['current_accuracy'],
            'total_cost': self.metrics['total_cost']
        }
    
    def run_full_cycle(self, X_unlabeled: np.ndarray, 
                      labeling_function: Callable) -> Dict[str, Any]:
        """
        Run one complete active learning cycle
        """
        # Stage 2: Predict and measure uncertainty
        predictions, uncertainty = self.predict_and_measure_uncertainty(X_unlabeled)
        
        # Stage 3: Select candidates
        candidates = self.select_candidates(X_unlabeled, uncertainty)
        
        # Stage 4: Get labels
        X_new, y_new = self.label_candidates(candidates, labeling_function)
        
        # Stage 5: Update dataset
        dataset_info = self.update_dataset()
        
        # Stage 6: Retrain
        retrain_results = self.retrain()
        
        # Stage 7: Deploy
        deploy_success = self.deploy_model(f"models/saved/model_v{self.iteration_count}.pkl")
        
        return {
            'cycle_completed': self.iteration_count,
            'samples_labeled': len(candidates),
            'total_labeled': self.metrics['total_labeled'],
            'accuracy': self.metrics['current_accuracy'],
            'improvement': retrain_results['improvement'],
            'cost': self.metrics['total_cost'],
            'deployed': deploy_success
        }
