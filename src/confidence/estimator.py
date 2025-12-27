"""
Confidence estimation using embedding similarity and entropy-based thresholds.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Dict, Tuple
import logging
from scipy.spatial.distance import cosine
from scipy.stats import entropy

logger = logging.getLogger(__name__)


class ConfidenceEstimator:
    """Estimates confidence for on-device inference using multiple methods."""
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize confidence estimator.
        
        Args:
            embedding_model: Sentence transformer model for embeddings
        """
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Thresholds for confidence estimation
        self.similarity_threshold = 0.75  # Minimum similarity for high confidence
        self.entropy_threshold = 2.5  # Maximum entropy for high confidence
        
    def estimate_confidence(
        self, 
        original_text: str, 
        rewritten_text: str,
        logits: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Estimate confidence using multiple methods.
        
        Args:
            original_text: Original input text
            rewritten_text: Rewritten output text
            logits: Model logits for entropy calculation (optional)
            
        Returns:
            Dictionary with confidence scores and methods
        """
        # Embedding similarity-based confidence
        similarity_score = self._embedding_similarity(original_text, rewritten_text)
        
        # Entropy-based confidence (if logits available)
        entropy_score = None
        if logits is not None:
            entropy_score = self._entropy_confidence(logits)
        
        # Combined confidence score
        if entropy_score is not None:
            combined_score = (similarity_score + entropy_score) / 2.0
        else:
            combined_score = similarity_score
        
        # Determine if high confidence
        is_high_confidence = (
            similarity_score >= self.similarity_threshold and
            (entropy_score is None or entropy_score >= (1.0 - self.entropy_threshold / 10.0))
        )
        
        return {
            "similarity_score": float(similarity_score),
            "entropy_score": float(entropy_score) if entropy_score is not None else None,
            "combined_score": float(combined_score),
            "is_high_confidence": is_high_confidence,
            "confidence_method": "embedding_similarity" if entropy_score is None else "combined"
        }
    
    def _embedding_similarity(self, text1: str, text2: str) -> float:
        """
        Calculate semantic similarity using embeddings.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score between 0 and 1
        """
        try:
            # Get embeddings
            embedding1 = self.embedding_model.encode(text1, convert_to_numpy=True)
            embedding2 = self.embedding_model.encode(text2, convert_to_numpy=True)
            
            # Calculate cosine similarity
            similarity = 1 - cosine(embedding1, embedding2)
            
            # Normalize to [0, 1]
            return max(0.0, min(1.0, similarity))
        except Exception as e:
            logger.error(f"Embedding similarity calculation failed: {e}")
            return 0.0
    
    def _entropy_confidence(self, logits: np.ndarray) -> float:
        """
        Calculate confidence based on prediction entropy.
        Lower entropy = higher confidence.
        
        Args:
            logits: Model logits (shape: [vocab_size] or [seq_len, vocab_size])
            
        Returns:
            Confidence score between 0 and 1
        """
        try:
            # Convert logits to probabilities
            if len(logits.shape) == 1:
                probs = self._softmax(logits)
                pred_entropy = entropy(probs)
            else:
                # Average entropy across sequence
                entropies = []
                for logit_vec in logits:
                    probs = self._softmax(logit_vec)
                    entropies.append(entropy(probs))
                pred_entropy = np.mean(entropies)
            
            # Convert entropy to confidence score
            # Lower entropy = higher confidence
            # Normalize based on typical entropy range (0 to log(vocab_size))
            max_entropy = np.log(len(logits) if len(logits.shape) == 1 else logits.shape[-1])
            confidence = 1.0 - (pred_entropy / max_entropy) if max_entropy > 0 else 0.0
            
            return max(0.0, min(1.0, confidence))
        except Exception as e:
            logger.error(f"Entropy confidence calculation failed: {e}")
            return 0.5  # Default to medium confidence
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax probabilities."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def should_escalate(self, confidence_scores: Dict[str, float]) -> bool:
        """
        Determine if request should be escalated to server.
        
        Args:
            confidence_scores: Confidence estimation results
            
        Returns:
            True if should escalate to server
        """
        combined_score = confidence_scores.get("combined_score", 0.0)
        is_high_confidence = confidence_scores.get("is_high_confidence", False)
        
        # Escalate if confidence is below threshold
        return not is_high_confidence or combined_score < self.similarity_threshold

