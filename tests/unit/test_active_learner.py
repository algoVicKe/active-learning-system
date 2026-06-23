"""
Unit Tests - IEEE 829 Compliant
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / 'src'))

from active_learner.core import ActiveLearner, ActiveLearningConfig

class TestActiveLearner:
    """Test suite for ActiveLearner"""
    
    @pytest.fixture
    def learner(self):
        config = ActiveLearningConfig(
            batch_size=50,
            min_labeled_samples=100,
            random_sampling_ratio=0.1
        )
        return ActiveLearner(config)
    
    @pytest.fixture
    def sample_data(self):
        X_labeled = np.random.randn(200, 10)
        y_labeled = np.random.randint(0, 2, 200)
        X_unlabeled = np.random.randn(300, 10)
        return X_labeled, y_labeled, X_unlabeled
    
    def test_bootstrap(self, learner, sample_data):
        X_labeled, y_labeled, _ = sample_data
        learner.bootstrap_initial_model(X_labeled, y_labeled)
        
        assert learner.model is not None
        assert learner.metrics['total_labeled'] == 200
    
    def test_prediction(self, learner, sample_data):
        X_labeled, y_labeled, X_unlabeled = sample_data
        learner.bootstrap_initial_model(X_labeled, y_labeled)
        
        predictions, uncertainty = learner.predict_and_measure_uncertainty(X_unlabeled)
        
        assert len(predictions) == 300
        assert len(uncertainty) == 300
        assert np.all(uncertainty >= 0)
    
    def test_candidate_selection(self, learner, sample_data):
        X_labeled, y_labeled, X_unlabeled = sample_data
        learner.bootstrap_initial_model(X_labeled, y_labeled)
        
        _, uncertainty = learner.predict_and_measure_uncertainty(X_unlabeled)
        candidates = learner.select_candidates(X_unlabeled, uncertainty)
        
        assert len(candidates) <= learner.config.batch_size
    
    def test_full_cycle(self, learner, sample_data):
        X_labeled, y_labeled, X_unlabeled = sample_data
        learner.bootstrap_initial_model(X_labeled, y_labeled)
        
        def mock_labeler(X):
            return np.random.randint(0, 2, len(X))
        
        result = learner.run_full_cycle(X_unlabeled, mock_labeler)
        
        assert 'accuracy' in result
        assert result['total_labeled'] > 0

if __name__ == "__main__":
    pytest.main([__file__, '-v'])
