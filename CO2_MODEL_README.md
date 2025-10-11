# SDG 11: CO2 Emissions Prediction Model

## Overview

This machine learning solution addresses **UN SDG 11: Sustainable Cities and Communities** by predicting CO2 emissions to help cities make data-driven decisions for sustainability.

## Features

✅ **Comprehensive Data Preprocessing**
- Automatic handling of missing values
- Categorical variable encoding
- Feature scaling and normalization

✅ **Supervised Learning Models**
- Random Forest Regressor
- Gradient Boosting Regressor
- Cross-validation for robust evaluation

✅ **Model Evaluation**
- Multiple performance metrics (R², RMSE, MAE)
- Visual performance dashboards
- Residual analysis
- Feature importance analysis

✅ **Ethical AI Evaluation**
- Bias detection across emission levels
- Fairness assessment
- Transparency and interpretability
- Social impact analysis
- Uncertainty quantification

✅ **AI-Powered Recommendations (NEW!)**
- Intelligent emission analysis using Hugging Face AI
- Context-aware policy recommendations
- Model reliability assessments
- SDG 11 impact statements
- Actionable insights for urban planners

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. **Set up Hugging Face API (for AI Recommendations)**:
   - Go to https://huggingface.co/settings/tokens
   - Create a new access token (read permissions are sufficient)
   - Set the environment variable:
     ```bash
     export HUGGINGFACE_API_KEY='your_token_here'
     ```
   - **Note**: AI recommendations are optional. The model will work without the API key, but you won't get AI-generated insights.

## Usage

1. **Download the dataset** from Kaggle:
   - Go to: https://www.kaggle.com/datasets/patricklford/global-co-emissions
   - Download the CSV file
   - Place it in the same directory as the script
   - Rename it to `co2_emissions.csv` (or update the `data_path` variable in the script)

2. **Run the model**:
```bash
python co2_emissions_model.py
```

   Or test the AI recommendations separately:
```bash
python ai_recommendations.py
```

3. **View results**:
   - `model_evaluation.png` - Performance metrics and visualizations
   - `ethical_evaluation.png` - Fairness, bias, and impact analysis
   - Console output with detailed analysis
   - AI-generated recommendations (if API key is configured)

## Dataset Requirements

The script expects a CSV file with CO2 emissions data. Common columns include:
- Country/Region
- Year
- CO2 emissions (various formats supported)
- Population
- GDP
- Other relevant features

The script automatically detects the target variable (CO2 emissions column).

## Output Visualizations

### Model Evaluation Dashboard
1. Model Comparison (R² scores)
2. RMSE Comparison
3. Actual vs Predicted scatter plot
4. Feature Importance
5. Residuals Distribution
6. Residuals vs Predicted
7. Cross-validation Performance
8. Prediction Error Distribution
9. Performance Summary

### Ethical AI Dashboard
1. Bias Detection across emission levels
2. Fairness Assessment
3. Model Interpretability
4. Systematic Error Analysis
5. Social Impact Assessment
6. Prediction Confidence Intervals

### AI-Powered Recommendations (with Hugging Face)
1. **Emission Level Analysis** - AI interprets predictions for different emission categories
2. **Actionable Recommendations** - Context-specific strategies for emission reduction
3. **Model Reliability Assessment** - AI evaluation of prediction trustworthiness
4. **Policy Recommendations** - Strategic guidance for city planners
5. **SDG 11 Impact Statement** - Connection to sustainability goals

## How This Supports SDG 11

This model helps achieve Sustainable Cities and Communities by:

- **Evidence-based policy**: Providing data-driven insights for urban planning
- **Emission reduction**: Identifying high-emission areas for targeted intervention
- **Progress tracking**: Monitoring advancement toward sustainability goals
- **Equitable action**: Ensuring fair and transparent climate policies
- **Resource optimization**: Helping cities allocate resources efficiently

## Ethical Considerations

The model includes comprehensive ethical evaluation:

✓ **Bias Detection**: Checks for performance disparities across different emission levels
✓ **Fairness**: Ensures consistent accuracy for all groups
✓ **Transparency**: Clear feature importance and interpretability
✓ **Impact**: Assesses potential social and environmental impacts
✓ **Uncertainty**: Quantifies prediction confidence levels

## Recommendations for Use

- Use as **decision support**, not replacement for expert judgment
- Combine predictions with local context and domain expertise
- Regularly update the model with new data
- Conduct periodic audits for bias and accuracy
- Communicate limitations transparently to stakeholders
- Ensure equitable access to insights across communities

## Model Performance

The script trains multiple models and automatically selects the best performer based on test R² score. Typical metrics include:

- **R² Score**: Measures how well the model explains variance
- **RMSE**: Root Mean Squared Error for prediction accuracy
- **MAE**: Mean Absolute Error for average prediction deviation
- **Cross-validation**: 5-fold CV for robust performance estimation

## Troubleshooting

**Issue**: Dataset not found
- **Solution**: Ensure the CSV file is in the correct location and update `data_path`

**Issue**: Column names not recognized
- **Solution**: The script auto-detects columns. If issues persist, check your dataset format

**Issue**: Memory errors
- **Solution**: For large datasets, consider sampling or using a machine with more RAM

**Issue**: AI recommendations not generating
- **Solution**: Check that `HUGGINGFACE_API_KEY` environment variable is set correctly
- **Solution**: Test API connection by running `python ai_recommendations.py`
- **Solution**: Ensure you have internet connectivity for API calls
- **Note**: The model works without AI recommendations if API key is not configured

**Issue**: API timeout errors
- **Solution**: Hugging Face models may take time to load initially. Wait and retry
- **Solution**: Check your API token has read permissions at https://huggingface.co/settings/tokens

## License

This project is open-source and supports the United Nations Sustainable Development Goals.

## Contact & Contribution

Contributions are welcome! This tool is designed to support climate action and sustainable urban development worldwide.
