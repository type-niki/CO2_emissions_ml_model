"""
AI-Powered Recommendations Generator using Hugging Face
Generates actionable insights and recommendations based on CO2 emission predictions
"""

import os
import json
import requests
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


class AIRecommendationEngine:
    """
    Uses Hugging Face API to generate intelligent recommendations
    for reducing CO2 emissions based on prediction results
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the AI Recommendation Engine

        Args:
            api_key: Hugging Face API key (or set HUGGINGFACE_API_KEY env variable)
        """
        self.api_key = api_key or os.getenv('HUGGINGFACE_API_KEY')

        if not self.api_key:
            raise ValueError(
                "Hugging Face API key not found. "
                "Set HUGGINGFACE_API_KEY environment variable or pass api_key parameter."
            )

        # Using a capable model for text generation
        self.api_url = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"
        self.headers = {"Authorization": f"Bearer {self.api_key}"}

    def _call_huggingface_api(self, prompt: str, max_tokens: int = 500) -> str:
        """
        Call Hugging Face Inference API

        Args:
            prompt: The input prompt for the model
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response
        """
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_tokens,
                "temperature": 0.7,
                "top_p": 0.95,
                "do_sample": True,
                "return_full_text": False
            }
        }

        try:
            response = requests.post(self.api_url, headers=self.headers, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()

            if isinstance(result, list) and len(result) > 0:
                return result[0].get('generated_text', '').strip()
            return str(result)

        except requests.exceptions.RequestException as e:
            return f"Error calling Hugging Face API: {str(e)}"

    def generate_emission_analysis(self,
                                   actual_emissions: float,
                                   predicted_emissions: float,
                                   feature_importance: Dict[str, float],
                                   emission_level: str) -> str:
        """
        Generate AI-powered analysis of emission predictions

        Args:
            actual_emissions: Actual CO2 emission value
            predicted_emissions: Model's predicted value
            feature_importance: Dictionary of feature names and their importance scores
            emission_level: Category (Low, Medium, High)

        Returns:
            AI-generated analysis text
        """

        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        features_text = ", ".join([f"{name} ({score:.2f})" for name, score in top_features])

        error_pct = abs((actual_emissions - predicted_emissions) / actual_emissions * 100)

        prompt = f"""[INST] You are an environmental scientist analyzing CO2 emissions data for SDG 11 (Sustainable Cities and Communities).

Emission Data:
- Actual CO2 Emissions: {actual_emissions:.2f}
- Predicted CO2 Emissions: {predicted_emissions:.2f}
- Prediction Error: {error_pct:.1f}%
- Emission Level: {emission_level}
- Top Contributing Factors: {features_text}

Provide a brief, professional analysis (2-3 sentences) of what these emission levels indicate and their implications for urban sustainability. [/INST]"""

        return self._call_huggingface_api(prompt, max_tokens=200)

    def generate_recommendations(self,
                                emission_level: str,
                                top_features: List[tuple],
                                region: Optional[str] = None) -> str:
        """
        Generate actionable recommendations for reducing emissions

        Args:
            emission_level: Category (Low, Medium-Low, Medium-High, High)
            top_features: List of (feature_name, importance_score) tuples
            region: Optional region/country name

        Returns:
            AI-generated recommendations
        """

        features_text = ", ".join([name for name, _ in top_features[:5]])
        region_text = f"for {region}" if region else ""

        prompt = f"""[INST] You are a sustainability consultant providing actionable recommendations for SDG 11 (Sustainable Cities).

Context:
- Emission Level: {emission_level}
- Key Contributing Factors: {features_text}
- Region: {region_text if region else 'General'}

Provide 3-4 specific, actionable recommendations {region_text} to reduce CO2 emissions. Focus on practical urban planning and policy measures. Be concise and professional. [/INST]"""

        return self._call_huggingface_api(prompt, max_tokens=400)

    def generate_comparative_insight(self,
                                    model_performance: Dict[str, float],
                                    bias_metrics: Dict[str, float]) -> str:
        """
        Generate insights about model performance and fairness

        Args:
            model_performance: Dictionary with R2, RMSE, MAE scores
            bias_metrics: Dictionary with bias disparity ratios

        Returns:
            AI-generated insights about model quality
        """

        prompt = f"""[INST] You are a machine learning expert evaluating an AI model for CO2 emissions prediction.

Model Performance:
- R² Score: {model_performance.get('r2', 0):.3f}
- RMSE: {model_performance.get('rmse', 0):.2f}
- MAE: {model_performance.get('mae', 0):.2f}

Fairness Metrics:
- Bias Disparity Ratio: {bias_metrics.get('disparity', 0):.2f}

Provide a brief professional assessment (2-3 sentences) of this model's reliability and fairness for making policy decisions about urban emissions. [/INST]"""

        return self._call_huggingface_api(prompt, max_tokens=200)

    def generate_policy_recommendations(self,
                                      high_emission_areas: int,
                                      avg_prediction_error: float,
                                      total_samples: int) -> str:
        """
        Generate high-level policy recommendations based on aggregate data

        Args:
            high_emission_areas: Number of high-emission cases identified
            avg_prediction_error: Average prediction error percentage
            total_samples: Total number of samples analyzed

        Returns:
            AI-generated policy recommendations
        """

        high_emission_pct = (high_emission_areas / total_samples * 100) if total_samples > 0 else 0

        prompt = f"""[INST] You are a climate policy advisor analyzing emission data for urban areas under SDG 11.

Analysis Results:
- Total Areas Analyzed: {total_samples}
- High Emission Areas: {high_emission_areas} ({high_emission_pct:.1f}%)
- Model Prediction Accuracy: {100 - avg_prediction_error:.1f}%

Based on this data, provide 3 strategic policy recommendations for city planners to achieve sustainable urban development and emission reduction. Be specific and actionable. [/INST]"""

        return self._call_huggingface_api(prompt, max_tokens=400)

    def generate_sdg11_impact_statement(self,
                                       emission_reduction_potential: float,
                                       affected_population: Optional[int] = None) -> str:
        """
        Generate statement about impact on SDG 11 goals

        Args:
            emission_reduction_potential: Estimated % reduction possible
            affected_population: Optional population that could benefit

        Returns:
            AI-generated impact statement
        """

        pop_text = f"affecting {affected_population:,} people" if affected_population else ""

        prompt = f"""[INST] You are a UN sustainability expert writing about SDG 11 (Sustainable Cities and Communities).

Project Impact:
- Estimated Emission Reduction Potential: {emission_reduction_potential:.1f}%
- Population Impact: {pop_text}

Write a brief, inspiring statement (2-3 sentences) about how this emission reduction contributes to SDG 11 goals of making cities inclusive, safe, resilient, and sustainable. [/INST]"""

        return self._call_huggingface_api(prompt, max_tokens=200)


def test_api_connection(api_key: str) -> bool:
    """
    Test if Hugging Face API key is valid

    Args:
        api_key: Hugging Face API key to test

    Returns:
        True if connection successful, False otherwise
    """
    try:
        engine = AIRecommendationEngine(api_key)
        test_prompt = "[INST] Say 'API connection successful' [/INST]"
        response = engine._call_huggingface_api(test_prompt, max_tokens=20)
        return len(response) > 0 and "Error" not in response
    except Exception as e:
        print(f"API connection test failed: {str(e)}")
        return False


if __name__ == "__main__":
    print("=" * 70)
    print("AI RECOMMENDATIONS ENGINE - TEST")
    print("=" * 70)

    api_key = os.getenv('HUGGINGFACE_API_KEY')

    if not api_key:
        print("\n⚠ Please set HUGGINGFACE_API_KEY environment variable")
        print("\nTo get your API key:")
        print("1. Go to https://huggingface.co/settings/tokens")
        print("2. Create a new token (read permissions)")
        print("3. Set it as environment variable:")
        print("   export HUGGINGFACE_API_KEY='your_token_here'")
    else:
        print("\n✓ API key found, testing connection...")

        if test_api_connection(api_key):
            print("✓ Connection successful!")

            engine = AIRecommendationEngine(api_key)

            print("\nGenerating sample recommendation...")
            recommendation = engine.generate_recommendations(
                emission_level="High",
                top_features=[("Population", 0.35), ("GDP", 0.28), ("Industrial_Activity", 0.22)],
                region="Urban Metropolitan Area"
            )

            print("\n" + "=" * 70)
            print("SAMPLE AI RECOMMENDATION:")
            print("=" * 70)
            print(recommendation)
            print("=" * 70)
        else:
            print("✗ Connection failed. Please check your API key.")
