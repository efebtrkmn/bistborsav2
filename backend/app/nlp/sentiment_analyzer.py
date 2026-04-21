import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    """
    Turkish Sentiment Analysis engine for BIST 100 News.
    Uses 'savasy/bert-base-turkish-sentiment-cased' model.
    """
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.getenv("NLP_MODEL", "savasy/bert-base-turkish-sentiment-cased")
        self.pipeline = None
        self._is_loaded = False
        
    def load_model(self):
        """Lazy load the transformers pipeline on CPU."""
        if self._is_loaded:
            return
            
        try:
            from transformers import pipeline
            # Force CPU for lower resource usage as required by the user
            self.pipeline = pipeline("sentiment-analysis", model=self.model_name, device=-1)
            self._is_loaded = True
            logger.info(f"[NLP] Model loaded successfully: {self.model_name}")
        except ImportError:
            logger.error("[NLP] transformers or torch not installed. Please install them.")
        except Exception as e:
            logger.error(f"[NLP] Error loading model {self.model_name}: {e}")

    def analyze(self, text: str) -> float:
        """
        Analyze the sentiment of a given text.
        Returns a continuous score from -1.0 (strongly negative) to 1.0 (strongly positive).
        """
        if not text or not text.strip():
            return 0.0
            
        if not self._is_loaded:
            self.load_model()
            
        if self.pipeline is None:
            return 0.0
            
        try:
            # Predict text (limit to 512 tokens to prevent crash)
            result = self.pipeline(text[:2000])[0]
            label = result['label']
            score = result['score'] # Confidence logic
            
            # savasy model outputs 'positive' or 'negative'
            if label.lower() == 'positive':
                return float(score) # positive impact
            elif label.lower() == 'negative':
                return -float(score) # negative impact
            else:
                return 0.0 # neutral
                
        except Exception as e:
            logger.error(f"[NLP] Error analyzing text: {e}")
            return 0.0

# Singleton NLP interface
nlp_engine = SentimentAnalyzer()
