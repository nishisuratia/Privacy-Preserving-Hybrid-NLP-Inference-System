#!/usr/bin/env python3
"""
Example usage of the Privacy-Preserving Hybrid NLP Inference System.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.orchestrator.hybrid import HybridOrchestrator
from src.evaluation.framework import EvaluationFramework
from src.metrics.tracker import MetricsTracker


def main():
    """Example usage."""
    print("Privacy-Preserving Hybrid NLP Inference System - Example\n")
    
    # Initialize orchestrator (no server endpoint = on-device only)
    print("Initializing hybrid orchestrator...")
    orchestrator = HybridOrchestrator(
        on_device_model="google/flan-t5-small",
        server_endpoint=None  # Set to server URL if available
    )
    
    # Initialize metrics tracker
    metrics_tracker = MetricsTracker()
    
    # Example texts to rewrite
    texts = [
        "Hello world, this is a test sentence.",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming the way we work."
    ]
    
    print("\nRewriting texts using hybrid inference:\n")
    
    for i, text in enumerate(texts, 1):
        print(f"{i}. Original: {text}")
        
        # Rewrite text
        result = orchestrator.rewrite(text, task_type="paraphrase")
        
        print(f"   Rewritten: {result['rewritten_text']}")
        print(f"   On-device: {result['on_device']}")
        print(f"   Confidence: {result.get('confidence_score', 0.0):.2f}")
        print(f"   Escalated: {result.get('escalated', False)}")
        print(f"   Latency: {result.get('latency_ms', 0.0):.2f} ms")
        print()
        
        # Record metrics
        metrics_tracker.record_request(
            on_device=result['on_device'],
            escalated=result.get('escalated', False),
            confidence=result.get('confidence_score', 0.0),
            latency_ms=result.get('latency_ms', 0.0)
        )
    
    # Print metrics
    print("\n" + "="*50)
    print("Metrics Summary:")
    print("="*50)
    
    orchestrator_metrics = orchestrator.get_metrics()
    print(f"Total requests: {orchestrator_metrics.get('total_requests', 0)}")
    print(f"On-device rate: {orchestrator_metrics.get('on_device_rate', 0.0):.2%}")
    print(f"Server exposure reduction: {orchestrator_metrics.get('server_exposure_reduction', 0.0):.2f}%")
    
    tracker_metrics = metrics_tracker.get_metrics()
    print(f"\nAverage latency: {tracker_metrics.get('avg_total_latency_ms', 0.0):.2f} ms")
    print(f"High confidence rate: {tracker_metrics.get('high_confidence_rate', 0.0):.2%}")
    
    # Example evaluation
    print("\n" + "="*50)
    print("Quality Evaluation Example:")
    print("="*50)
    
    from src.evaluation.quality import QualityEvaluator
    evaluator = QualityEvaluator()
    
    original = texts[0]
    rewritten = orchestrator.rewrite(original, task_type="paraphrase")
    
    quality = evaluator.evaluate(
        original,
        rewritten['rewritten_text'],
        "on_device" if rewritten['on_device'] else "server"
    )
    
    print(f"Original: {original}")
    print(f"Rewritten: {rewritten['rewritten_text']}")
    print(f"\nQuality Metrics:")
    print(f"  Semantic Similarity: {quality['semantic_similarity']:.2f}")
    print(f"  Semantic Drift: {quality['semantic_drift']:.2f}")
    print(f"  Meets Quality Threshold: {quality['meets_quality_threshold']}")


if __name__ == "__main__":
    main()

