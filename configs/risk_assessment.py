"""
Phase 5: Risk Assessment Module
Converts model predictions to safety badges based on thresholds.yaml configuration.

This module will be used by:
1. The Streamlit app for real-time safety assessment
2. Testing/validation scripts
3. Any future audio analysis tools
"""

from __future__ import annotations
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

class RiskAssessment:
    """
    Risk assessment system that converts model predictions to safety badges.
    
    Based on Phase 5 policy:
    - Load unsafe class mappings from thresholds.yaml
    - Apply confidence thresholds to determine risk level
    - Generate user-friendly safety messages
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize risk assessment with configuration.
        
        Args:
            config_path: Path to thresholds.yaml. If None, uses default location.
        """
        if config_path is None:
            # Default path from project root
            project_root = Path(__file__).parent.parent
            config_path = project_root / "configs" / "thresholds.yaml"
        
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        # Extract key settings for fast access
        self.unsafe_labels = self.config["unsafe_labels"]
        self.default_threshold = self.config["risk_threshold_default"]
        self.threshold_range = self.config["risk_threshold_range"]
        self.safety_tips = self.config["safety_tips"]
        self.display = self.config["display"]
        
        print(f"[info] Risk assessment loaded with {len(self.unsafe_labels)} unsafe classes")
        print(f"[info] Default threshold: {self.default_threshold}")
    
    def _load_config(self) -> Dict:
        """Load and validate thresholds.yaml configuration."""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration not found: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # Validate required keys
        required_keys = ["unsafe_labels", "risk_threshold_default", "risk_threshold_range"]
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing required configuration key: {key}")
        
        return config
    
    def assess_risk(self, 
                   predictions: np.ndarray, 
                   class_names: List[str], 
                   threshold: Optional[float] = None) -> Dict:
        """
        Assess risk level based on model predictions.
        
        Args:
            predictions: Model softmax outputs (probabilities)
            class_names: List of class names corresponding to predictions
            threshold: Risk threshold (uses default if None)
            
        Returns:
            Dictionary with risk assessment results:
            - is_unsafe: bool
            - badge_text: str
            - badge_color: str
            - badge_icon: str
            - detected_risks: List[Tuple[str, float]]
            - safety_message: str
            - max_unsafe_prob: float
        """
        if threshold is None:
            threshold = self.default_threshold
        
        # Find unsafe class predictions
        detected_risks = []
        max_unsafe_prob = 0.0
        
        for i, class_name in enumerate(class_names):
            if class_name in self.unsafe_labels:
                prob = float(predictions[i])
                max_unsafe_prob = max(max_unsafe_prob, prob)
                
                if prob >= threshold:
                    detected_risks.append((class_name, prob))
        
        # Determine safety status
        is_unsafe = len(detected_risks) > 0
        
        if is_unsafe:
            # Unsafe badge
            badge_config = self.display["unsafe_badge"]
            badge_text = badge_config["text"]
            badge_color = badge_config["color"]
            badge_icon = badge_config["icon"]
            
            # Generate safety message
            if detected_risks:
                primary_risk = max(detected_risks, key=lambda x: x[1])[0]  # Highest confidence risk
                safety_message = self.safety_tips.get(primary_risk, self.safety_tips["default"])
            else:
                safety_message = self.safety_tips["default"]
        else:
            # Safe badge
            badge_config = self.display["safe_badge"]
            badge_text = badge_config["text"]
            badge_color = badge_config["color"]
            badge_icon = badge_config["icon"]
            safety_message = ""
        
        return {
            "is_unsafe": is_unsafe,
            "badge_text": badge_text,
            "badge_color": badge_color,
            "badge_icon": badge_icon,
            "detected_risks": detected_risks,
            "safety_message": safety_message,
            "max_unsafe_prob": max_unsafe_prob,
            "threshold_used": threshold
        }
    
    def get_top_predictions(self, 
                           predictions: np.ndarray, 
                           class_names: List[str], 
                           top_n: Optional[int] = None) -> List[Dict]:
        """
        Get formatted top predictions for display.
        
        Args:
            predictions: Model softmax outputs
            class_names: Class names
            top_n: Number of top predictions (uses config default if None)
            
        Returns:
            List of prediction dictionaries with class, confidence, percentage
        """
        if top_n is None:
            top_n = self.config["prediction_display"]["show_top_n"]
        
        # Get top indices
        top_indices = np.argsort(predictions)[::-1][:top_n]
        
        results = []
        for idx in top_indices:
            prob = float(predictions[idx])
            
            # Skip very low confidence predictions
            min_threshold = self.config["prediction_display"]["confidence_threshold"]
            if prob < min_threshold:
                continue
                
            results.append({
                "class": class_names[idx],
                "confidence": prob,
                "percentage": prob * 100,
                "is_unsafe": class_names[idx] in self.unsafe_labels
            })
        
        return results
    
    def get_threshold_slider_config(self) -> Dict:
        """Get configuration for Streamlit threshold slider."""
        range_config = self.threshold_range
        return {
            "min_value": range_config["min"],
            "max_value": range_config["max"],
            "value": self.default_threshold,  # Default value
            "step": range_config["step"]
        }
    
    def format_risk_summary(self, assessment: Dict) -> str:
        """
        Format risk assessment as human-readable summary.
        
        Args:
            assessment: Result from assess_risk()
            
        Returns:
            Formatted summary string
        """
        if assessment["is_unsafe"]:
            risks_text = ", ".join([f"{cls}({prob:.2%})" for cls, prob in assessment["detected_risks"]])
            return f"⚠️ {assessment['badge_text']}: {risks_text}"
        else:
            if assessment["max_unsafe_prob"] > 0:
                return f"✅ {assessment['badge_text']} (max unsafe: {assessment['max_unsafe_prob']:.2%})"
            else:
                return f"✅ {assessment['badge_text']}"


# Utility function for quick risk assessment
def assess_audio_risk(predictions: np.ndarray, 
                     class_names: List[str], 
                     threshold: float = 0.60) -> Tuple[bool, str]:
    """
    Quick risk assessment function for simple use cases.
    
    Args:
        predictions: Model softmax outputs
        class_names: Class names
        threshold: Risk threshold
        
    Returns:
        Tuple of (is_unsafe, summary_message)
    """
    risk_assessor = RiskAssessment()
    assessment = risk_assessor.assess_risk(predictions, class_names, threshold)
    summary = risk_assessor.format_risk_summary(assessment)
    
    return assessment["is_unsafe"], summary


# Test the risk assessment system
def test_risk_assessment():
    """Test function to verify risk assessment works correctly."""
    print("Testing Risk Assessment System...")
    
    # Mock predictions (UrbanSound8K classes)
    class_names = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 
                   'drilling', 'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']
    
    # Test case 1: High gun_shot confidence (should be unsafe)
    predictions1 = np.array([0.05, 0.02, 0.01, 0.03, 0.10, 0.05, 0.70, 0.02, 0.01, 0.01])
    
    # Test case 2: All safe sounds (should be safe)
    predictions2 = np.array([0.30, 0.20, 0.15, 0.10, 0.08, 0.07, 0.03, 0.04, 0.02, 0.01])
    
    risk_assessor = RiskAssessment()
    
    print("\nTest Case 1 (High gun_shot):")
    assessment1 = risk_assessor.assess_risk(predictions1, class_names)
    print(f"  Result: {risk_assessor.format_risk_summary(assessment1)}")
    
    print("\nTest Case 2 (Safe sounds):")
    assessment2 = risk_assessor.assess_risk(predictions2, class_names)
    print(f"  Result: {risk_assessor.format_risk_summary(assessment2)}")
    
    print("\n✅ Risk assessment test completed!")


if __name__ == "__main__":
    test_risk_assessment()