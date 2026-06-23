#!/usr/bin/env python3
"""
Active Learning System - Main Entry Point
IEEE 12207-2017 Compliant
"""

import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import numpy as np
from sklearn.datasets import make_classification
from active_learner.core import ActiveLearner, ActiveLearningConfig
from services.monitoring import PerformanceMonitor
from utils.logger import setup_logging
from utils.config import ConfigManager

# Setup logging
logger = setup_logging(log_level="INFO", log_file="logs/active_learning.log")

def main():
    """Main execution entry point"""
    logger.info("=" * 60)
    logger.info("Active Learning System Starting")
    logger.info("=" * 60)
    
    # Load configuration
    config = ConfigManager()
    config.load("config/production.yaml")
    
    # Generate synthetic data for demonstration
    logger.info("Generating synthetic data...")
    X_labeled, y_labeled = make_classification(
        n_samples=500, n_features=20, n_informative=10,
        n_redundant=5, random_state=42
    )
    X_unlabeled, _ = make_classification(
        n_samples=1000, n_features=20, n_informative=10,
        n_redundant=5, random_state=43
    )
    
    # Initialize active learner
    learner_config = ActiveLearningConfig(
        batch_size=100,
        uncertainty_threshold=0.45,
        max_iterations=5,
        min_labeled_samples=500,
        random_sampling_ratio=0.1
    )
    
    learner = ActiveLearner(learner_config)
    
    # Stage 1: Bootstrap
    logger.info("Stage 1: Bootstrapping initial model...")
    learner.bootstrap_initial_model(X_labeled, y_labeled)
    
    # Initialize monitoring
    monitor = PerformanceMonitor("logs/metrics.json")
    
    # Define labeling function (simulated)
    def simulate_labeling(X):
        """Simulate human labeling with some noise"""
        noise = np.random.randn(len(X)) * 0.1
        labels = (X[:, 0] + X[:, 1] + noise > 0).astype(int)
        return labels
    
    # Run active learning cycles
    for cycle in range(3):
        logger.info(f"\n--- Active Learning Cycle {cycle + 1} ---")
        
        result = learner.run_full_cycle(X_unlabeled, simulate_labeling)
        
        monitor.record({
            'iteration': cycle + 1,
            'accuracy': result['accuracy'],
            'labeled_samples': result['total_labeled'],
            'total_cost': result['cost'],
            'improvement': result['improvement']
        })
        
        logger.info(f"Cycle {cycle + 1} complete:")
        logger.info(f"  Accuracy: {result['accuracy']:.4f}")
        logger.info(f"  Improvement: {result['improvement']:.4f}")
        logger.info(f"  Total labeled: {result['total_labeled']}")
        logger.info(f"  Cost: ${result['cost']:.2f}")
    
    # Calculate ROI
    roi = monitor.calculate_roi()
    logger.info("\n" + "=" * 60)
    logger.info("Active Learning Results")
    logger.info("=" * 60)
    logger.info(f"Accuracy Improvement: {roi.get('accuracy_improvement', 0):.4f}")
    logger.info(f"Total Cost: ${roi.get('total_cost', 0):.2f}")
    logger.info(f"ROI: {roi.get('roi', 0):.2f}%")
    
    status = learner.get_status()
    logger.info(f"Final Status: {status}")
    
    return learner, monitor

if __name__ == "__main__":
    main()
