"""
Quality evaluation framework for hybrid text generation.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Tuple
import logging
from scipy.spatial.distance import cosine

logger = logging.getLogger(__name__)


class QualityEvaluator:
    """Evaluates quality of rewritten text using multiple metrics."""
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize quality evaluator.
        
        Args:
            embedding_model: Model for semantic similarity
        """
        logger.info(f"Loading quality evaluation model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Quality thresholds
        self.semantic_similarity_threshold = 0.70
        self.semantic_drift_threshold = 0.15  # Maximum acceptable drift
    
    def evaluate(
        self,
        original_text: str,
        rewritten_text: str,
        inference_type: str = "on_device"
    ) -> Dict[str, float]:
        """
        Evaluate quality of rewritten text.
        
        Args:
            original_text: Original input text
            rewritten_text: Rewritten output text
            inference_type: "on_device" or "server"
            
        Returns:
            Dictionary with quality metrics
        """
        # Semantic similarity
        semantic_sim = self._semantic_similarity(original_text, rewritten_text)
        
        # Semantic drift (how much meaning changed)
        semantic_drift = 1.0 - semantic_sim
        
        # Basic quality checks
        meets_threshold = semantic_sim >= self.semantic_similarity_threshold
        
        return {
            "semantic_similarity": float(semantic_sim),
            "semantic_drift": float(semantic_drift),
            "meets_quality_threshold": meets_threshold,
            "inference_type": inference_type,
            "bleu_score": 0.0,  # Would need nltk for BLEU
            "rouge_score": 0.0  # Would need rouge-score library
        }
    
    def _semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts."""
        try:
            embedding1 = self.embedding_model.encode(text1, convert_to_numpy=True)
            embedding2 = self.embedding_model.encode(text2, convert_to_numpy=True)
            
            similarity = 1 - cosine(embedding1, embedding2)
            return max(0.0, min(1.0, similarity))
        except Exception as e:
            logger.error(f"Semantic similarity calculation failed: {e}")
            return 0.0
    
    def batch_evaluate(
        self,
        pairs: List[Tuple[str, str]],
        inference_types: List[str]
    ) -> Dict[str, List[float]]:
        """
        Evaluate multiple text pairs in batch.
        
        Args:
            pairs: List of (original, rewritten) text pairs
            inference_types: List of inference types for each pair
            
        Returns:
            Dictionary with lists of metrics
        """
        results = {
            "semantic_similarities": [],
            "semantic_drifts": [],
            "meets_threshold": []
        }
        
        for (original, rewritten), inf_type in zip(pairs, inference_types):
            eval_result = self.evaluate(original, rewritten, inf_type)
            results["semantic_similarities"].append(eval_result["semantic_similarity"])
            results["semantic_drifts"].append(eval_result["semantic_drift"])
            results["meets_threshold"].append(eval_result["meets_quality_threshold"])
        
        return results
    
    def compare_on_device_vs_server(
        self,
        original_text: str,
        on_device_rewritten: str,
        server_rewritten: str
    ) -> Dict[str, float]:
        """
        Compare quality between on-device and server outputs.
        
        Args:
            original_text: Original input
            on_device_rewritten: On-device output
            server_rewritten: Server output
            
        Returns:
            Comparison metrics
        """
        on_device_eval = self.evaluate(original_text, on_device_rewritten, "on_device")
        server_eval = self.evaluate(original_text, server_rewritten, "server")
        
        # Calculate drift between on-device and server
        on_device_embedding = self.embedding_model.encode(on_device_rewritten, convert_to_numpy=True)
        server_embedding = self.embedding_model.encode(server_rewritten, convert_to_numpy=True)
        inter_model_drift = 1 - (1 - cosine(on_device_embedding, server_embedding))
        
        return {
            "on_device_similarity": on_device_eval["semantic_similarity"],
            "server_similarity": server_eval["semantic_similarity"],
            "similarity_difference": server_eval["semantic_similarity"] - on_device_eval["semantic_similarity"],
            "inter_model_drift": float(inter_model_drift),
            "on_device_drift": on_device_eval["semantic_drift"],
            "server_drift": server_eval["semantic_drift"]
        }

