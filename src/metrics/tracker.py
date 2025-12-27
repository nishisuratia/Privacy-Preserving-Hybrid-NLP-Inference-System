"""
Metrics tracking and monitoring for hybrid inference system.
"""

import logging
from typing import Dict, List
from datetime import datetime, timedelta
from collections import defaultdict
import threading

logger = logging.getLogger(__name__)


class MetricsTracker:
    """Tracks metrics for hybrid inference system."""
    
    def __init__(self):
        """Initialize metrics tracker."""
        self.metrics = defaultdict(list)
        self.lock = threading.Lock()
        
        # Key metrics
        self.counters = {
            "total_requests": 0,
            "on_device_count": 0,
            "server_count": 0,
            "escalated_count": 0,
            "high_confidence_count": 0,
            "low_confidence_count": 0
        }
        
        self.timings = {
            "on_device_latencies": [],
            "server_latencies": [],
            "total_latencies": []
        }
        
        self.quality_scores = {
            "on_device_similarities": [],
            "server_similarities": [],
            "semantic_drifts": []
        }
    
    def record_request(
        self,
        on_device: bool,
        escalated: bool,
        confidence: float,
        latency_ms: float,
        quality_score: float = None
    ):
        """
        Record a request metric.
        
        Args:
            on_device: Whether inference was on-device
            escalated: Whether request was escalated
            confidence: Confidence score
            latency_ms: Latency in milliseconds
            quality_score: Quality score (optional)
        """
        with self.lock:
            self.counters["total_requests"] += 1
            
            if on_device:
                self.counters["on_device_count"] += 1
                self.timings["on_device_latencies"].append(latency_ms)
            else:
                self.counters["server_count"] += 1
                self.timings["server_latencies"].append(latency_ms)
            
            if escalated:
                self.counters["escalated_count"] += 1
            
            if confidence >= 0.75:
                self.counters["high_confidence_count"] += 1
            else:
                self.counters["low_confidence_count"] += 1
            
            self.timings["total_latencies"].append(latency_ms)
            
            if quality_score is not None:
                if on_device:
                    self.quality_scores["on_device_similarities"].append(quality_score)
                else:
                    self.quality_scores["server_similarities"].append(quality_score)
    
    def record_quality(
        self,
        semantic_similarity: float,
        semantic_drift: float,
        inference_type: str
    ):
        """
        Record quality metrics.
        
        Args:
            semantic_similarity: Semantic similarity score
            semantic_drift: Semantic drift score
            inference_type: "on_device" or "server"
        """
        with self.lock:
            self.quality_scores["semantic_drifts"].append(semantic_drift)
            
            if inference_type == "on_device":
                self.quality_scores["on_device_similarities"].append(semantic_similarity)
            else:
                self.quality_scores["server_similarities"].append(semantic_similarity)
    
    def get_metrics(self, time_range: str = "24h") -> Dict:
        """
        Get aggregated metrics.
        
        Args:
            time_range: Time range for metrics ("1h", "24h", "7d")
            
        Returns:
            Dictionary with aggregated metrics
        """
        with self.lock:
            total = self.counters["total_requests"]
            if total == 0:
                return {"error": "No metrics available"}
            
            # Calculate averages
            avg_on_device_latency = (
                sum(self.timings["on_device_latencies"]) / len(self.timings["on_device_latencies"])
                if self.timings["on_device_latencies"] else 0.0
            )
            
            avg_server_latency = (
                sum(self.timings["server_latencies"]) / len(self.timings["server_latencies"])
                if self.timings["server_latencies"] else 0.0
            )
            
            avg_total_latency = (
                sum(self.timings["total_latencies"]) / len(self.timings["total_latencies"])
                if self.timings["total_latencies"] else 0.0
            )
            
            # Calculate quality metrics
            avg_on_device_similarity = (
                sum(self.quality_scores["on_device_similarities"]) / len(self.quality_scores["on_device_similarities"])
                if self.quality_scores["on_device_similarities"] else 0.0
            )
            
            avg_server_similarity = (
                sum(self.quality_scores["server_similarities"]) / len(self.quality_scores["server_similarities"])
                if self.quality_scores["server_similarities"] else 0.0
            )
            
            avg_drift = (
                sum(self.quality_scores["semantic_drifts"]) / len(self.quality_scores["semantic_drifts"])
                if self.quality_scores["semantic_drifts"] else 0.0
            )
            
            # Calculate rates
            on_device_rate = self.counters["on_device_count"] / total
            server_rate = self.counters["server_count"] / total
            escalation_rate = self.counters["escalated_count"] / total
            
            # Server exposure reduction
            server_exposure_reduction = (1.0 - server_rate) * 100.0
            
            return {
                "total_requests": total,
                "on_device_count": self.counters["on_device_count"],
                "server_count": self.counters["server_count"],
                "on_device_rate": on_device_rate,
                "server_rate": server_rate,
                "escalation_rate": escalation_rate,
                "avg_on_device_latency_ms": avg_on_device_latency,
                "avg_server_latency_ms": avg_server_latency,
                "avg_total_latency_ms": avg_total_latency,
                "avg_on_device_similarity": avg_on_device_similarity,
                "avg_server_similarity": avg_server_similarity,
                "avg_semantic_drift": avg_drift,
                "server_exposure_reduction": server_exposure_reduction,
                "high_confidence_rate": self.counters["high_confidence_count"] / total if total > 0 else 0.0,
                "low_confidence_rate": self.counters["low_confidence_count"] / total if total > 0 else 0.0
            }
    
    def reset(self):
        """Reset all metrics."""
        with self.lock:
            self.counters.clear()
            self.timings.clear()
            self.quality_scores.clear()
            self.metrics.clear()

