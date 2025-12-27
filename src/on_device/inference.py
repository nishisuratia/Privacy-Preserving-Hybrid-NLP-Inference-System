"""
On-device transformer model inference for privacy-preserving text rewriting.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from typing import Dict, Optional
import time
import logging

logger = logging.getLogger(__name__)


class OnDeviceInference:
    """On-device inference using lightweight transformer models."""
    
    def __init__(self, model_name: str = "google/flan-t5-small", device: Optional[str] = None):
        """
        Initialize on-device inference engine.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ('cpu', 'cuda', or None for auto-detection)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        
        logger.info(f"Loading on-device model: {model_name} on {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Create pipeline for text generation
        self.pipeline = pipeline(
            "text2text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if self.device == "cuda" else -1
        )
        
        logger.info("On-device model loaded successfully")
    
    def rewrite(self, text: str, task_type: str = "paraphrase", **kwargs) -> Dict:
        """
        Rewrite text using on-device model.
        
        Args:
            text: Input text to rewrite
            task_type: Type of rewriting task
            **kwargs: Additional generation parameters
            
        Returns:
            Dictionary with rewritten text and metadata
        """
        start_time = time.time()
        
        # Construct prompt based on task type
        prompt = self._construct_prompt(text, task_type)
        
        # Generate with on-device model
        generation_params = {
            "max_length": kwargs.get("max_length", 512),
            "num_beams": kwargs.get("num_beams", 4),
            "temperature": kwargs.get("temperature", 0.7),
            "do_sample": kwargs.get("do_sample", True),
            **kwargs
        }
        
        try:
            outputs = self.pipeline(
                prompt,
                **generation_params
            )
            
            rewritten_text = outputs[0]["generated_text"] if isinstance(outputs, list) else outputs["generated_text"]
            
            latency_ms = (time.time() - start_time) * 1000
            
            return {
                "rewritten_text": rewritten_text,
                "on_device": True,
                "latency_ms": latency_ms,
                "model_name": self.model_name,
                "device": self.device
            }
        except Exception as e:
            logger.error(f"On-device inference failed: {e}")
            raise
    
    def _construct_prompt(self, text: str, task_type: str) -> str:
        """Construct prompt for the given task type."""
        prompts = {
            "paraphrase": f"Paraphrase the following text: {text}",
            "summarize": f"Summarize the following text: {text}",
            "rewrite": f"Rewrite the following text: {text}",
            "formal": f"Rewrite the following text in formal language: {text}",
            "casual": f"Rewrite the following text in casual language: {text}",
        }
        
        return prompts.get(task_type, f"Rewrite the following text: {text}")
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        return {
            "model_name": self.model_name,
            "device": self.device,
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "model_type": type(self.model).__name__
        }

