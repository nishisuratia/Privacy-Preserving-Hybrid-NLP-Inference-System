"""
gRPC server implementation for hybrid inference service.
"""

import grpc
import logging
from concurrent import futures
import time
from typing import Dict
import sys
import os

# Add proto directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

from ..orchestrator.hybrid import HybridOrchestrator
from ..evaluation.quality import QualityEvaluator

logger = logging.getLogger(__name__)


class HybridInferenceServiceImpl:
    """gRPC service implementation."""
    
    def __init__(
        self,
        orchestrator: HybridOrchestrator,
        quality_evaluator: QualityEvaluator
    ):
        """
        Initialize service.
        
        Args:
            orchestrator: Hybrid orchestrator
            quality_evaluator: Quality evaluator
        """
        self.orchestrator = orchestrator
        self.quality_evaluator = quality_evaluator
    
    def RewriteText(self, request, context):
        """Handle rewrite text request."""
        try:
            import inference_pb2
            
            start_time = time.time()
            
            # Perform hybrid inference
            result = self.orchestrator.rewrite(
                text=request.text,
                task_type=request.task_type,
                force_server=request.force_server
            )
            
            latency_ms = (time.time() - start_time) * 1000
            
            return inference_pb2.RewriteResponse(
                rewritten_text=result["rewritten_text"],
                on_device=result.get("on_device", False),
                confidence_score=result.get("confidence_score", 0.0),
                confidence_method=result.get("confidence_method", "unknown"),
                escalated=result.get("escalated", False),
                latency_ms=latency_ms,
                metadata=result.get("metadata", {})
            )
        except Exception as e:
            logger.error(f"RewriteText failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return inference_pb2.RewriteResponse()
    
    def EvaluateQuality(self, request, context):
        """Handle quality evaluation request."""
        try:
            import inference_pb2
            
            quality = self.quality_evaluator.evaluate(
                original_text=request.original_text,
                rewritten_text=request.rewritten_text,
                inference_type=request.inference_type
            )
            
            return inference_pb2.QualityResponse(
                semantic_similarity=quality["semantic_similarity"],
                bleu_score=quality["bleu_score"],
                rouge_score=quality["rouge_score"],
                semantic_drift=quality["semantic_drift"],
                meets_quality_threshold=quality["meets_quality_threshold"]
            )
        except Exception as e:
            logger.error(f"EvaluateQuality failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return inference_pb2.QualityResponse()
    
    def GetMetrics(self, request, context):
        """Handle metrics request."""
        try:
            import inference_pb2
            
            metrics = self.orchestrator.get_metrics()
            
            return inference_pb2.MetricsResponse(
                total_requests=metrics.get("total_requests", 0),
                on_device_count=metrics.get("on_device_count", 0),
                server_count=metrics.get("server_count", 0),
                avg_confidence=metrics.get("avg_confidence", 0.0),
                avg_latency_ms=metrics.get("avg_latency_ms", 0.0),
                server_exposure_reduction=metrics.get("server_exposure_reduction", 0.0),
                quality_score=0.0,  # Would need to track this
                quality_metrics={}
            )
        except Exception as e:
            logger.error(f"GetMetrics failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return inference_pb2.MetricsResponse()


def serve(port: int = 50051, server_endpoint: str = None):
    """Start gRPC server."""
    try:
        import inference_pb2_grpc
    except ImportError:
        logger.error("gRPC stubs not found. Run 'make proto' to generate them.")
        return
    
    # Initialize components
    orchestrator = HybridOrchestrator(server_endpoint=server_endpoint)
    quality_evaluator = QualityEvaluator()
    
    # Create service
    service = HybridInferenceServiceImpl(orchestrator, quality_evaluator)
    
    # Create gRPC server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    inference_pb2_grpc.add_HybridInferenceServiceServicer_to_server(service, server)
    
    server.add_insecure_port(f'[::]:{port}')
    server.start()
    
    logger.info(f"gRPC server started on port {port}")
    
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Shutting down server")
        server.stop(0)

