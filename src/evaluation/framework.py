"""
Offline and online evaluation framework for hybrid text generation.
"""

import logging
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from datetime import datetime
from .quality import QualityEvaluator
from ..orchestrator.hybrid import HybridOrchestrator

logger = logging.getLogger(__name__)


class EvaluationFramework:
    """Comprehensive evaluation framework for hybrid inference system."""
    
    def __init__(
        self,
        orchestrator: HybridOrchestrator,
        quality_evaluator: Optional[QualityEvaluator] = None
    ):
        """
        Initialize evaluation framework.
        
        Args:
            orchestrator: Hybrid orchestrator instance
            quality_evaluator: Quality evaluator (created if None)
        """
        self.orchestrator = orchestrator
        self.quality_evaluator = quality_evaluator or QualityEvaluator()
        
        # Evaluation history
        self.evaluation_history = []
    
    def offline_evaluate(
        self,
        test_dataset: List[Dict[str, str]],
        task_type: str = "paraphrase"
    ) -> Dict[str, float]:
        """
        Run offline evaluation on test dataset.
        
        Args:
            test_dataset: List of dicts with 'original' and optionally 'expected' keys
            task_type: Task type for rewriting
            
        Returns:
            Evaluation metrics
        """
        logger.info(f"Starting offline evaluation on {len(test_dataset)} samples")
        
        results = {
            "on_device_results": [],
            "server_results": [],
            "hybrid_results": [],
            "quality_metrics": []
        }
        
        for i, sample in enumerate(test_dataset):
            original = sample["original"]
            
            # Test hybrid inference
            hybrid_result = self.orchestrator.rewrite(original, task_type)
            
            # Evaluate quality
            quality = self.quality_evaluator.evaluate(
                original,
                hybrid_result["rewritten_text"],
                "on_device" if hybrid_result["on_device"] else "server"
            )
            
            results["hybrid_results"].append({
                "original": original,
                "rewritten": hybrid_result["rewritten_text"],
                "on_device": hybrid_result["on_device"],
                "confidence": hybrid_result.get("confidence_score", 0.0),
                "quality": quality
            })
            
            results["quality_metrics"].append(quality)
            
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(test_dataset)} samples")
        
        # Calculate aggregate metrics
        metrics = self._calculate_aggregate_metrics(results)
        
        logger.info(f"Offline evaluation complete. Metrics: {metrics}")
        return metrics
    
    def online_evaluate(
        self,
        original_text: str,
        rewritten_text: str,
        inference_type: str,
        metadata: Optional[Dict] = None
    ) -> Dict[str, float]:
        """
        Run online evaluation on a single sample.
        
        Args:
            original_text: Original input
            rewritten_text: Rewritten output
            inference_type: "on_device" or "server"
            metadata: Additional metadata
            
        Returns:
            Evaluation metrics
        """
        quality = self.quality_evaluator.evaluate(
            original_text,
            rewritten_text,
            inference_type
        )
        
        # Store in history
        self.evaluation_history.append({
            "timestamp": datetime.now().isoformat(),
            "original": original_text,
            "rewritten": rewritten_text,
            "inference_type": inference_type,
            "quality": quality,
            "metadata": metadata or {}
        })
        
        return quality
    
    def detect_semantic_drift(
        self,
        window_size: int = 100
    ) -> Dict[str, float]:
        """
        Detect semantic drift in recent evaluations.
        
        Args:
            window_size: Number of recent samples to analyze
            
        Returns:
            Drift metrics
        """
        if len(self.evaluation_history) < window_size:
            return {"error": "Insufficient data"}
        
        recent = self.evaluation_history[-window_size:]
        
        on_device_drifts = [
            e["quality"]["semantic_drift"]
            for e in recent
            if e["inference_type"] == "on_device"
        ]
        
        server_drifts = [
            e["quality"]["semantic_drift"]
            for e in recent
            if e["inference_type"] == "server"
        ]
        
        avg_on_device_drift = np.mean(on_device_drifts) if on_device_drifts else 0.0
        avg_server_drift = np.mean(server_drifts) if server_drifts else 0.0
        
        return {
            "avg_on_device_drift": float(avg_on_device_drift),
            "avg_server_drift": float(avg_server_drift),
            "drift_reduction": float(avg_on_device_drift - avg_server_drift),
            "samples_analyzed": len(recent)
        }
    
    def _calculate_aggregate_metrics(self, results: Dict) -> Dict[str, float]:
        """Calculate aggregate metrics from evaluation results."""
        quality_metrics = results["quality_metrics"]
        
        if not quality_metrics:
            return {}
        
        semantic_similarities = [m["semantic_similarity"] for m in quality_metrics]
        semantic_drifts = [m["semantic_drift"] for m in quality_metrics]
        
        hybrid_results = results["hybrid_results"]
        on_device_count = sum(1 for r in hybrid_results if r["on_device"])
        server_count = len(hybrid_results) - on_device_count
        
        return {
            "avg_semantic_similarity": float(np.mean(semantic_similarities)),
            "avg_semantic_drift": float(np.mean(semantic_drifts)),
            "on_device_rate": on_device_count / len(hybrid_results) if hybrid_results else 0.0,
            "server_rate": server_count / len(hybrid_results) if hybrid_results else 0.0,
            "quality_threshold_met_rate": sum(
                1 for m in quality_metrics if m["meets_quality_threshold"]
            ) / len(quality_metrics) if quality_metrics else 0.0
        }
    
    def get_evaluation_summary(self) -> Dict:
        """Get summary of all evaluations."""
        if not self.evaluation_history:
            return {"message": "No evaluations yet"}
        
        total = len(self.evaluation_history)
        on_device = sum(1 for e in self.evaluation_history if e["inference_type"] == "on_device")
        
        avg_quality = np.mean([
            e["quality"]["semantic_similarity"]
            for e in self.evaluation_history
        ])
        
        return {
            "total_evaluations": total,
            "on_device_count": on_device,
            "server_count": total - on_device,
            "avg_quality_score": float(avg_quality),
            "server_exposure_reduction": ((total - (total - on_device)) / total * 100.0) if total > 0 else 0.0
        }

