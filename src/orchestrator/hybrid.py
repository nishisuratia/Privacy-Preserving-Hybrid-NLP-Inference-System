"""
Hybrid inference orchestrator that coordinates on-device and server-side inference.
"""

import logging
from typing import Dict, Optional
import time
from ..on_device.inference import OnDeviceInference
from ..confidence.estimator import ConfidenceEstimator
from ..server.client import ServerClient

logger = logging.getLogger(__name__)


class HybridOrchestrator:
    """Orchestrates hybrid on-device + server inference with fallback logic."""
    
    def __init__(
        self,
        on_device_model: str = "google/flan-t5-small",
        server_endpoint: Optional[str] = None,
        confidence_threshold: float = 0.75
    ):
        """
        Initialize hybrid orchestrator.
        
        Args:
            on_device_model: Model name for on-device inference
            server_endpoint: Server endpoint URL (None if server unavailable)
            confidence_threshold: Minimum confidence to avoid escalation
        """
        logger.info("Initializing hybrid orchestrator")
        
        # Initialize on-device inference
        self.on_device_engine = OnDeviceInference(model_name=on_device_model)
        
        # Initialize confidence estimator
        self.confidence_estimator = ConfidenceEstimator()
        
        # Initialize server client (if endpoint provided)
        self.server_client = None
        if server_endpoint:
            self.server_client = ServerClient(endpoint=server_endpoint)
        
        self.confidence_threshold = confidence_threshold
        
        # Metrics tracking
        self.metrics = {
            "total_requests": 0,
            "on_device_count": 0,
            "server_count": 0,
            "escalated_count": 0,
            "total_latency_ms": 0.0
        }
    
    def rewrite(
        self,
        text: str,
        task_type: str = "paraphrase",
        force_server: bool = False,
        **kwargs
    ) -> Dict:
        """
        Rewrite text using hybrid inference strategy.
        
        Args:
            text: Input text to rewrite
            task_type: Type of rewriting task
            force_server: Force server-side inference (bypass on-device)
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with rewritten text and metadata
        """
        self.metrics["total_requests"] += 1
        start_time = time.time()
        
        # Force server if requested
        if force_server and self.server_client:
            logger.info("Forcing server-side inference")
            return self._server_inference(text, task_type, start_time, **kwargs)
        
        # Try on-device inference first
        try:
            logger.info("Attempting on-device inference")
            on_device_result = self.on_device_engine.rewrite(text, task_type, **kwargs)
            rewritten_text = on_device_result["rewritten_text"]
            
            # Estimate confidence
            confidence_result = self.confidence_estimator.estimate_confidence(
                original_text=text,
                rewritten_text=rewritten_text
            )
            
            confidence_score = confidence_result["combined_score"]
            should_escalate = self.confidence_estimator.should_escalate(confidence_result)
            
            # Check if we should escalate to server
            if should_escalate and self.server_client:
                logger.info(f"Low confidence ({confidence_score:.2f}), escalating to server")
                self.metrics["escalated_count"] += 1
                return self._server_inference(text, task_type, start_time, **kwargs)
            
            # Use on-device result
            self.metrics["on_device_count"] += 1
            latency_ms = (time.time() - start_time) * 1000
            self.metrics["total_latency_ms"] += latency_ms
            
            return {
                **on_device_result,
                "confidence_score": confidence_score,
                "confidence_method": confidence_result["confidence_method"],
                "escalated": False,
                "latency_ms": latency_ms
            }
            
        except Exception as e:
            logger.error(f"On-device inference failed: {e}")
            
            # Fallback to server if available
            if self.server_client:
                logger.info("Falling back to server due to on-device error")
                return self._server_inference(text, task_type, start_time, **kwargs)
            else:
                raise
    
    def _server_inference(
        self,
        text: str,
        task_type: str,
        start_time: float,
        **kwargs
    ) -> Dict:
        """Perform server-side inference."""
        if not self.server_client:
            raise RuntimeError("Server client not available")
        
        try:
            result = self.server_client.rewrite(text, task_type, **kwargs)
            self.metrics["server_count"] += 1
            
            latency_ms = (time.time() - start_time) * 1000
            self.metrics["total_latency_ms"] += latency_ms
            
            return {
                **result,
                "on_device": False,
                "escalated": True,
                "latency_ms": latency_ms
            }
        except Exception as e:
            logger.error(f"Server inference failed: {e}")
            raise
    
    def get_metrics(self) -> Dict:
        """Get current metrics."""
        total = self.metrics["total_requests"]
        if total == 0:
            return self.metrics
        
        return {
            **self.metrics,
            "avg_confidence": 0.0,  # Would need to track this separately
            "avg_latency_ms": self.metrics["total_latency_ms"] / total,
            "server_exposure_reduction": (
                (1.0 - (self.metrics["server_count"] / total)) * 100.0
                if total > 0 else 0.0
            ),
            "on_device_rate": self.metrics["on_device_count"] / total,
            "server_rate": self.metrics["server_count"] / total,
            "escalation_rate": self.metrics["escalated_count"] / total
        }

