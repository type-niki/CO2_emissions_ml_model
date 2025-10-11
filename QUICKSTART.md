# Quick Start Guide

## Get Started in 5 Minutes!

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Get Your Hugging Face API Key (Optional but Recommended)

1. Go to https://huggingface.co/settings/tokens
2. Create a new **Read** token
3. Set environment variable:

```bash
export HUGGINGFACE_API_KEY='hf_your_token_here'
```

**Note**: AI recommendations work without this, but you'll get much better insights with it!

### Step 3: Download Dataset

1. Visit https://www.kaggle.com/datasets/patricklford/global-co-emissions
2. Download the CSV file
3. Place it in the project folder as `co2_emissions.csv`

### Step 4: Run the Model

```bash
python co2_emissions_model.py
```

### Step 5: View Results

Check the generated files:
- `model_evaluation.png` - Model performance dashboard
- `ethical_evaluation.png` - Fairness and bias analysis
- Console output for AI recommendations

## What You'll Get

✅ **Predictive Model** - Accurate CO2 emission predictions
✅ **Visual Dashboards** - 9 comprehensive charts
✅ **Ethical Analysis** - Bias detection and fairness metrics
✅ **AI Recommendations** - Actionable insights for reducing emissions
✅ **Policy Guidance** - Strategic recommendations for city planners

## Example Output

```
======================================================================
SDG 11: SUSTAINABLE CITIES - CO2 EMISSIONS PREDICTION MODEL
Machine Learning for Climate Action
======================================================================

LOADING AND EXPLORING DATA
Dataset Shape: (1000, 8)
Features: Population, GDP, Industrial_Activity, ...

TRAINING MODELS
Training Random Forest...
  Test R²: 0.9234
  Test RMSE: 125.43

✓ Best model: Random Forest

AI-POWERED RECOMMENDATIONS
1. EMISSION LEVEL ANALYSIS
   High Emission Level: These elevated CO2 levels indicate...
2. ACTIONABLE RECOMMENDATIONS
   For High Emission Areas:
   - Implement green building codes...
   - Expand public transit infrastructure...
...
```

## Next Steps

- Explore the visualizations
- Read the AI recommendations
- Customize the model for your specific region
- Share findings with policy makers

## Need Help?

See full documentation in `CO2_MODEL_README.md`
Hugging Face setup: `HUGGINGFACE_SETUP.md`

---

**Contributing to SDG 11: Sustainable Cities and Communities** 🌍
