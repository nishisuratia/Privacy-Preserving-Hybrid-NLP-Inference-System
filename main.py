#!/usr/bin/env python3
"""
Main entry point for privacy-preserving hybrid NLP inference system.
"""

import argparse
import logging
import sys
from src.orchestrator.hybrid import HybridOrchestrator
from src.evaluation.framework import EvaluationFramework
from src.metrics.tracker import MetricsTracker

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Privacy-Preserving Hybrid NLP Inference System")
    parser.add_argument("--mode", choices=["client", "server"], default="client",
                       help="Run mode: client or server")
    parser.add_argument("--server-endpoint", type=str, default=None,
                       help="Server endpoint URL")
    parser.add_argument("--port", type=int, default=50051,
                       help="Server port (for server mode)")
    parser.add_argument("--on-device-model", type=str, default="google/flan-t5-small",
                       help="On-device model name")
    parser.add_argument("--text", type=str, default=None,
                       help="Text to rewrite (for client mode)")
    parser.add_argument("--task-type", type=str, default="paraphrase",
                       help="Task type: paraphrase, summarize, rewrite")
    
    args = parser.parse_args()
    
    if args.mode == "server":
        logger.info("Starting server mode")
        from src.server.service import serve
        serve(port=args.port, server_endpoint=None)
    else:
        logger.info("Starting client mode")
        
        # Initialize orchestrator
        orchestrator = HybridOrchestrator(
            on_device_model=args.on_device_model,
            server_endpoint=args.server_endpoint
        )
        
        # Initialize metrics tracker
        metrics_tracker = MetricsTracker()
        
        if args.text:
            # Single text rewriting
            logger.info(f"Rewriting text: {args.text[:50]}...")
            result = orchestrator.rewrite(args.text, args.task_type)
            
            print(f"\nOriginal: {args.text}")
            print(f"Rewritten: {result['rewritten_text']}")
            print(f"On-device: {result['on_device']}")
            print(f"Confidence: {result.get('confidence_score', 0.0):.2f}")
            print(f"Escalated: {result.get('escalated', False)}")
            print(f"Latency: {result.get('latency_ms', 0.0):.2f} ms")
            
            # Record metrics
            metrics_tracker.record_request(
                on_device=result['on_device'],
                escalated=result.get('escalated', False),
                confidence=result.get('confidence_score', 0.0),
                latency_ms=result.get('latency_ms', 0.0)
            )
            
            # Print metrics
            metrics = orchestrator.get_metrics()
            print(f"\nMetrics:")
            print(f"  Total requests: {metrics.get('total_requests', 0)}")
            print(f"  On-device rate: {metrics.get('on_device_rate', 0.0):.2%}")
            print(f"  Server exposure reduction: {metrics.get('server_exposure_reduction', 0.0):.2f}%")
        else:
            print("No text provided. Use --text to specify text to rewrite.")
            print("\nExample:")
            print("  python main.py --text 'Hello world' --task-type paraphrase")


if __name__ == "__main__":
    main()

