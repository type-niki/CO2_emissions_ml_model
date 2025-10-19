"""
SDG 11: Sustainable Cities and Communities - CO2 Emissions Prediction Model

This script analyzes global CO2 emissions data to help cities and countries
make data-driven decisions for reducing emissions and achieving sustainability goals.

Key Features:
- Data preprocessing and cleaning
- Supervised learning model (Random Forest & Gradient Boosting)
- Model evaluation with multiple metrics
- Ethical AI evaluation (bias detection, fairness assessment)
- Clean visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
import os
import warnings
warnings.filterwarnings('ignore')
import sys
import io

# Fix Windows encoding issues
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

try:
    from ai_recommendations import AIRecommendationEngine
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False
    print("⚠ AI Recommendations module not available. Install requirements or set HUGGINGFACE_API_KEY.")

# Set style for clean visualizations
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class CO2EmissionsPredictor:
    """
    Machine Learning model to predict CO2 emissions for sustainable urban planning.
    Supports SDG 11: Sustainable Cities and Communities
    """

    def __init__(self, data_path, enable_ai=True):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.enable_ai = enable_ai and AI_AVAILABLE
        self.ai_engine = None

        if self.enable_ai:
            try:
                self.ai_engine = AIRecommendationEngine()
                print("✓ AI Recommendations Engine initialized")
            except Exception as e:
                print(f"⚠ Could not initialize AI engine: {str(e)}")
                print("Continuing without AI recommendations...")
                self.enable_ai = False

    def load_and_explore_data(self):
        """Load dataset and perform initial exploration"""
        print("=" * 70)
        print("LOADING AND EXPLORING DATA")
        print("=" * 70)

        # Try different common formats
        try:
            self.df = pd.read_csv(self.data_path)
        except:
            try:
                self.df = pd.read_csv(self.data_path, encoding='latin-1')
            except:
                self.df = pd.read_excel(self.data_path)

        print(f"\nDataset Shape: {self.df.shape}")
        print(f"\nColumns: {list(self.df.columns)}")
        print(f"\nFirst few rows:")
        print(self.df.head())
        print(f"\nData Types:")
        print(self.df.dtypes)
        print(f"\nMissing Values:")
        print(self.df.isnull().sum())
        print(f"\nBasic Statistics:")
        print(self.df.describe())

        return self.df

    def preprocess_data(self, target_column=None):
        """
        Preprocess the data: handle missing values, encode categorical variables,
        and prepare features for modeling
        """
        print("\n" + "=" * 70)
        print("PREPROCESSING DATA")
        print("=" * 70)

        # Identify numeric and categorical columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()

        print(f"\nNumeric columns: {numeric_cols}")
        print(f"Categorical columns: {categorical_cols}")

        # Auto-detect target column if not specified
        if target_column is None:
            # Look for common CO2 emission column names
            co2_keywords = ['co2', 'emission', 'carbon', 'ghg', 'greenhouse']
            for col in numeric_cols:
                if any(keyword in col.lower() for keyword in co2_keywords):
                    target_column = col
                    break

            # If still not found, use last numeric column
            if target_column is None:
                target_column = numeric_cols[-1]

        print(f"\nTarget variable: {target_column}")

        # Handle missing values
        # For numeric: fill with median
        for col in numeric_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].median(), inplace=True)

        # For categorical: fill with mode
        for col in categorical_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col].fillna(self.df[col].mode()[0], inplace=True)

        # Encode categorical variables
        le = LabelEncoder()
        for col in categorical_cols:
            self.df[f'{col}_encoded'] = le.fit_transform(self.df[col].astype(str))

        # Prepare features and target
        exclude_cols = [target_column] + categorical_cols
        feature_cols = [col for col in self.df.columns if col not in exclude_cols]

        # Select only numeric features
        feature_cols = [col for col in feature_cols if self.df[col].dtype in [np.int64, np.float64]]

        self.feature_names = feature_cols
        X = self.df[feature_cols]
        y = self.df[target_column]

        print(f"\nFeatures used: {feature_cols}")
        print(f"Feature matrix shape: {X.shape}")
        print(f"Target variable shape: {y.shape}")

        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Scale features
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

        print(f"\nTraining set size: {self.X_train.shape[0]}")
        print(f"Test set size: {self.X_test.shape[0]}")

        return self.X_train, self.X_test, self.y_train, self.y_test

    def train_models(self):
        """Train multiple supervised learning models"""
        print("\n" + "=" * 70)
        print("TRAINING MODELS")
        print("=" * 70)

        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }

        results = {}

        for name, model in models.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train, self.y_train)

            # Cross-validation
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='r2')

            # Predictions
            train_pred = model.predict(self.X_train)
            test_pred = model.predict(self.X_test)

            # Metrics
            results[name] = {
                'model': model,
                'cv_r2_mean': cv_scores.mean(),
                'cv_r2_std': cv_scores.std(),
                'train_r2': r2_score(self.y_train, train_pred),
                'test_r2': r2_score(self.y_test, test_pred),
                'train_rmse': np.sqrt(mean_squared_error(self.y_train, train_pred)),
                'test_rmse': np.sqrt(mean_squared_error(self.y_test, test_pred)),
                'test_mae': mean_absolute_error(self.y_test, test_pred),
                'test_pred': test_pred
            }

            print(f"  Cross-val R²: {results[name]['cv_r2_mean']:.4f} (+/- {results[name]['cv_r2_std']:.4f})")
            print(f"  Train R²: {results[name]['train_r2']:.4f}")
            print(f"  Test R²: {results[name]['test_r2']:.4f}")
            print(f"  Test RMSE: {results[name]['test_rmse']:.4f}")
            print(f"  Test MAE: {results[name]['test_mae']:.4f}")

        # Select best model based on test R²
        best_model_name = max(results, key=lambda x: results[x]['test_r2'])
        self.model = results[best_model_name]['model']

        print(f"\n✓ Best model: {best_model_name}")

        return results, best_model_name

    def evaluate_model(self, results, best_model_name):
        """Comprehensive model evaluation with visualizations"""
        print("\n" + "=" * 70)
        print("MODEL EVALUATION")
        print("=" * 70)

        # Create visualizations
        fig = plt.figure(figsize=(16, 12))

        # 1. Model Comparison
        ax1 = plt.subplot(3, 3, 1)
        model_names = list(results.keys())
        test_r2_scores = [results[name]['test_r2'] for name in model_names]
        colors = ['#2ecc71' if name == best_model_name else '#3498db' for name in model_names]
        ax1.bar(model_names, test_r2_scores, color=colors)
        ax1.set_ylabel('R² Score', fontsize=10)
        ax1.set_title('Model Comparison (Test R²)', fontsize=11, fontweight='bold')
        ax1.set_ylim([0, 1])
        for i, v in enumerate(test_r2_scores):
            ax1.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)

        # 2. RMSE Comparison
        ax2 = plt.subplot(3, 3, 2)
        test_rmse_scores = [results[name]['test_rmse'] for name in model_names]
        ax2.bar(model_names, test_rmse_scores, color=colors)
        ax2.set_ylabel('RMSE', fontsize=10)
        ax2.set_title('Model Comparison (Test RMSE)', fontsize=11, fontweight='bold')
        for i, v in enumerate(test_rmse_scores):
            ax2.text(i, v + max(test_rmse_scores)*0.02, f'{v:.2f}', ha='center', fontsize=9)

        # 3. Actual vs Predicted
        ax3 = plt.subplot(3, 3, 3)
        test_pred = results[best_model_name]['test_pred']
        ax3.scatter(self.y_test, test_pred, alpha=0.5, s=30, color='#3498db')
        ax3.plot([self.y_test.min(), self.y_test.max()],
                [self.y_test.min(), self.y_test.max()],
                'r--', lw=2, label='Perfect Prediction')
        ax3.set_xlabel('Actual Emissions', fontsize=10)
        ax3.set_ylabel('Predicted Emissions', fontsize=10)
        ax3.set_title('Actual vs Predicted (Best Model)', fontsize=11, fontweight='bold')
        ax3.legend(fontsize=8)

        # 4. Feature Importance
        ax4 = plt.subplot(3, 3, 4)
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[-10:]  # Top 10 features
            ax4.barh(range(len(indices)), importances[indices], color='#9b59b6')
            ax4.set_yticks(range(len(indices)))
            ax4.set_yticklabels([self.feature_names[i] for i in indices], fontsize=8)
            ax4.set_xlabel('Importance', fontsize=10)
            ax4.set_title('Top 10 Feature Importance', fontsize=11, fontweight='bold')

        # 5. Residuals Distribution
        ax5 = plt.subplot(3, 3, 5)
        residuals = self.y_test - test_pred
        ax5.hist(residuals, bins=30, color='#e74c3c', alpha=0.7, edgecolor='black')
        ax5.axvline(x=0, color='black', linestyle='--', linewidth=2)
        ax5.set_xlabel('Residuals', fontsize=10)
        ax5.set_ylabel('Frequency', fontsize=10)
        ax5.set_title('Residuals Distribution', fontsize=11, fontweight='bold')

        # 6. Residuals vs Predicted
        ax6 = plt.subplot(3, 3, 6)
        ax6.scatter(test_pred, residuals, alpha=0.5, s=30, color='#e67e22')
        ax6.axhline(y=0, color='black', linestyle='--', linewidth=2)
        ax6.set_xlabel('Predicted Emissions', fontsize=10)
        ax6.set_ylabel('Residuals', fontsize=10)
        ax6.set_title('Residuals vs Predicted', fontsize=11, fontweight='bold')

        # 7. Cross-validation scores
        ax7 = plt.subplot(3, 3, 7)
        cv_means = [results[name]['cv_r2_mean'] for name in model_names]
        cv_stds = [results[name]['cv_r2_std'] for name in model_names]
        ax7.bar(model_names, cv_means, yerr=cv_stds, color=colors, capsize=5)
        ax7.set_ylabel('CV R² Score', fontsize=10)
        ax7.set_title('Cross-Validation Performance', fontsize=11, fontweight='bold')
        ax7.set_ylim([0, 1])

        # 8. Prediction Error
        ax8 = plt.subplot(3, 3, 8)
        error_percentage = np.abs((self.y_test - test_pred) / self.y_test) * 100
        ax8.hist(error_percentage, bins=30, color='#1abc9c', alpha=0.7, edgecolor='black')
        ax8.set_xlabel('Percentage Error (%)', fontsize=10)
        ax8.set_ylabel('Frequency', fontsize=10)
        ax8.set_title('Prediction Error Distribution', fontsize=11, fontweight='bold')
        median_error = np.median(error_percentage)
        ax8.axvline(x=median_error, color='red', linestyle='--', linewidth=2,
                   label=f'Median: {median_error:.1f}%')
        ax8.legend(fontsize=8)

        # 9. Performance Summary
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')
        summary_text = f"""
        MODEL PERFORMANCE SUMMARY

        Best Model: {best_model_name}

        Metrics:
        • R² Score: {results[best_model_name]['test_r2']:.4f}
        • RMSE: {results[best_model_name]['test_rmse']:.4f}
        • MAE: {results[best_model_name]['test_mae']:.4f}
        • CV R² Mean: {results[best_model_name]['cv_r2_mean']:.4f}

        Dataset:
        • Training samples: {len(self.y_train)}
        • Test samples: {len(self.y_test)}
        • Features: {len(self.feature_names)}
        """
        ax9.text(0.1, 0.5, summary_text, fontsize=10, verticalalignment='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.suptitle('SDG 11: CO2 Emissions Prediction - Model Evaluation Dashboard',
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        print("\n✓ Evaluation visualizations saved to 'model_evaluation.png'")

        return fig

    def ethical_evaluation(self, results, best_model_name):
        """
        Evaluate model for ethical considerations:
        - Fairness across different groups
        - Bias detection
        - Transparency and interpretability
        - Social impact assessment
        """
        print("\n" + "=" * 70)
        print("ETHICAL AI EVALUATION")
        print("=" * 70)

        fig = plt.figure(figsize=(16, 10))

        # 1. Check for prediction bias across different ranges
        print("\n1. BIAS DETECTION")
        print("-" * 70)

        test_pred = results[best_model_name]['test_pred']

        # Divide into quantiles
        quantiles = pd.qcut(self.y_test, q=4, labels=['Low', 'Medium-Low', 'Medium-High', 'High'])

        bias_analysis = pd.DataFrame({
            'Actual': self.y_test,
            'Predicted': test_pred,
            'Quantile': quantiles
        })

        ax1 = plt.subplot(2, 3, 1)
        quantile_errors = []
        for q in ['Low', 'Medium-Low', 'Medium-High', 'High']:
            subset = bias_analysis[bias_analysis['Quantile'] == q]
            mae = mean_absolute_error(subset['Actual'], subset['Predicted'])
            quantile_errors.append(mae)
            print(f"  {q} emissions - MAE: {mae:.4f}, Samples: {len(subset)}")

        colors_bias = ['#27ae60', '#f39c12', '#e67e22', '#c0392b']
        ax1.bar(['Low', 'Med-Low', 'Med-High', 'High'], quantile_errors, color=colors_bias)
        ax1.set_ylabel('Mean Absolute Error', fontsize=10)
        ax1.set_xlabel('Emission Level', fontsize=10)
        ax1.set_title('Prediction Bias Across Emission Levels', fontsize=11, fontweight='bold')

        # Calculate bias disparity
        bias_disparity = max(quantile_errors) / min(quantile_errors)
        print(f"\n  Bias Disparity Ratio: {bias_disparity:.2f}")
        if bias_disparity < 1.5:
            print("  ✓ Low bias - Model performs consistently across groups")
        elif bias_disparity < 2.5:
            print("  ⚠ Moderate bias - Some disparity in performance")
        else:
            print("  ✗ High bias - Significant performance disparity detected")

        # 2. Fairness: Prediction distribution
        print("\n2. FAIRNESS ASSESSMENT")
        print("-" * 70)

        ax2 = plt.subplot(2, 3, 2)
        for q, color in zip(['Low', 'Medium-Low', 'Medium-High', 'High'], colors_bias):
            subset = bias_analysis[bias_analysis['Quantile'] == q]
            error_pct = np.abs((subset['Actual'] - subset['Predicted']) / subset['Actual']) * 100
            ax2.hist(error_pct, alpha=0.5, label=q, bins=20, color=color)
        ax2.set_xlabel('Percentage Error (%)', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Error Distribution by Emission Level', fontsize=11, fontweight='bold')
        ax2.legend(fontsize=8)

        print("  Checking if model treats all groups fairly...")
        for q in ['Low', 'Medium-Low', 'Medium-High', 'High']:
            subset = bias_analysis[bias_analysis['Quantile'] == q]
            error_pct = np.abs((subset['Actual'] - subset['Predicted']) / subset['Actual']) * 100
            print(f"  {q}: Median Error = {np.median(error_pct):.2f}%, Std = {np.std(error_pct):.2f}%")

        # 3. Transparency: Feature importance
        print("\n3. TRANSPARENCY & INTERPRETABILITY")
        print("-" * 70)

        ax3 = plt.subplot(2, 3, 3)
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[-8:]
            ax3.barh(range(len(indices)), importances[indices], color='#3498db')
            ax3.set_yticks(range(len(indices)))
            ax3.set_yticklabels([self.feature_names[i] for i in indices], fontsize=9)
            ax3.set_xlabel('Importance', fontsize=10)
            ax3.set_title('Model Interpretability: Key Drivers', fontsize=11, fontweight='bold')

            print("  Top factors influencing CO2 emissions predictions:")
            for idx in indices[::-1]:
                print(f"    • {self.feature_names[idx]}: {importances[idx]:.4f}")

        # 4. Over/Under-prediction analysis
        print("\n4. SYSTEMATIC ERROR ANALYSIS")
        print("-" * 70)

        ax4 = plt.subplot(2, 3, 4)
        residuals = self.y_test - test_pred
        over_pred = np.sum(residuals < 0)
        under_pred = np.sum(residuals > 0)

        ax4.pie([over_pred, under_pred], labels=['Over-prediction', 'Under-prediction'],
               colors=['#e74c3c', '#3498db'], autopct='%1.1f%%', startangle=90)
        ax4.set_title('Prediction Direction Balance', fontsize=11, fontweight='bold')

        print(f"  Over-predictions: {over_pred} ({over_pred/len(residuals)*100:.1f}%)")
        print(f"  Under-predictions: {under_pred} ({under_pred/len(residuals)*100:.1f}%)")

        imbalance = abs(over_pred - under_pred) / len(residuals)
        if imbalance < 0.1:
            print("  ✓ Balanced - No systematic over/under-prediction")
        else:
            print(f"  ⚠ Imbalanced - {imbalance*100:.1f}% systematic bias detected")

        # 5. Impact Assessment
        print("\n5. SOCIAL IMPACT ASSESSMENT")
        print("-" * 70)

        ax5 = plt.subplot(2, 3, 5)
        ax5.axis('off')

        impact_text = """
        POTENTIAL IMPACTS OF THIS MODEL:

        ✓ POSITIVE IMPACTS:
        • Helps cities identify emission reduction
          opportunities
        • Enables evidence-based policy decisions
        • Supports SDG 11 sustainability goals
        • Promotes transparency in climate action
        • Can guide resource allocation efficiently

        ⚠ RISKS & LIMITATIONS:
        • Predictions should not be sole decision factor
        • Model may not capture sudden policy changes
        • Historical bias in data may be reflected
        • Requires regular updates with new data
        • Context-specific factors may be missing

        RECOMMENDATIONS:
        • Use as decision support, not replacement
        • Combine with expert knowledge
        • Regular audits for bias and accuracy
        • Transparent communication of limitations
        • Ensure equitable access to insights
        """

        ax5.text(0.05, 0.95, impact_text, fontsize=9, verticalalignment='top',
                family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

        print("  This model can support SDG 11 by:")
        print("    • Enabling data-driven urban planning")
        print("    • Identifying high-emission areas for intervention")
        print("    • Tracking progress toward emission reduction targets")
        print("    • Supporting equitable climate action across communities")

        # 6. Uncertainty quantification
        print("\n6. UNCERTAINTY & CONFIDENCE")
        print("-" * 70)

        ax6 = plt.subplot(2, 3, 6)
        errors = np.abs(self.y_test - test_pred)
        confidence_levels = []
        percentiles = [50, 75, 90, 95]

        for p in percentiles:
            threshold = np.percentile(errors, p)
            confidence_levels.append(threshold)
            print(f"  {p}% of predictions within ±{threshold:.4f} of actual value")

        ax6.bar([f'{p}%' for p in percentiles], confidence_levels, color='#16a085')
        ax6.set_ylabel('Error Threshold', fontsize=10)
        ax6.set_xlabel('Confidence Level', fontsize=10)
        ax6.set_title('Prediction Confidence Intervals', fontsize=11, fontweight='bold')

        plt.suptitle('SDG 11: Ethical AI Evaluation Dashboard - Fairness, Bias & Impact Analysis',
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig('ethical_evaluation.png', dpi=300, bbox_inches='tight')
        print("\n✓ Ethical evaluation visualizations saved to 'ethical_evaluation.png'")

        # Final ethical score
        print("\n" + "=" * 70)
        print("ETHICAL SCORE SUMMARY")
        print("=" * 70)

        ethical_scores = {
            'Bias Fairness': 100 - min((bias_disparity - 1) * 50, 50),
            'Prediction Balance': 100 - (imbalance * 100),
            'Model Transparency': 100 if hasattr(self.model, 'feature_importances_') else 50,
            'Performance Consistency': results[best_model_name]['test_r2'] * 100
        }

        for criterion, score in ethical_scores.items():
            print(f"  {criterion}: {score:.1f}/100")

        overall_ethical_score = np.mean(list(ethical_scores.values()))
        print(f"\n  Overall Ethical AI Score: {overall_ethical_score:.1f}/100")

        if overall_ethical_score >= 80:
            print("  ✓ EXCELLENT - Model meets high ethical standards")
        elif overall_ethical_score >= 60:
            print("  ✓ GOOD - Model is ethically sound with minor considerations")
        elif overall_ethical_score >= 40:
            print("  ⚠ FAIR - Model has ethical concerns to address")
        else:
            print("  ✗ POOR - Significant ethical issues require attention")

        return fig

    def generate_ai_recommendations(self, results, best_model_name):
        """
        Generate AI-powered recommendations using Hugging Face API
        """
        if not self.enable_ai or not self.ai_engine:
            print("\n⚠ AI Recommendations not available. Set HUGGINGFACE_API_KEY to enable.")
            return

        print("\n" + "=" * 70)
        print("AI-POWERED RECOMMENDATIONS")
        print("=" * 70)
        print("\nGenerating intelligent insights using Hugging Face AI...")

        test_pred = results[best_model_name]['test_pred']

        quantiles = pd.qcut(self.y_test, q=4, labels=['Low', 'Medium-Low', 'Medium-High', 'High'])
        bias_analysis = pd.DataFrame({
            'Actual': self.y_test,
            'Predicted': test_pred,
            'Quantile': quantiles
        })

        print("\n1. EMISSION LEVEL ANALYSIS")
        print("-" * 70)

        for emission_level in ['Low', 'Medium-High', 'High']:
            subset = bias_analysis[bias_analysis['Quantile'] == emission_level]
            if len(subset) > 0:
                sample_idx = subset.index[0]
                actual = self.y_test.iloc[sample_idx] if hasattr(self.y_test, 'iloc') else self.y_test[sample_idx]
                predicted = test_pred[sample_idx] if isinstance(test_pred, np.ndarray) else test_pred.iloc[sample_idx]

                if hasattr(self.model, 'feature_importances_'):
                    feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
                else:
                    feature_importance = {name: 1.0/len(self.feature_names) for name in self.feature_names}

                print(f"\n{emission_level} Emission Level:")
                analysis = self.ai_engine.generate_emission_analysis(
                    actual_emissions=float(actual),
                    predicted_emissions=float(predicted),
                    feature_importance=feature_importance,
                    emission_level=emission_level
                )
                print(f"  {analysis}")

        print("\n\n2. ACTIONABLE RECOMMENDATIONS")
        print("-" * 70)

        if hasattr(self.model, 'feature_importances_'):
            top_features = sorted(
                zip(self.feature_names, self.model.feature_importances_),
                key=lambda x: x[1],
                reverse=True
            )[:5]
        else:
            top_features = [(name, 1.0/len(self.feature_names)) for name in self.feature_names[:5]]

        for emission_level in ['Medium-High', 'High']:
            print(f"\nFor {emission_level} Emission Areas:")
            recommendations = self.ai_engine.generate_recommendations(
                emission_level=emission_level,
                top_features=top_features
            )
            print(f"  {recommendations}")

        print("\n\n3. MODEL RELIABILITY ASSESSMENT")
        print("-" * 70)

        model_performance = {
            'r2': results[best_model_name]['test_r2'],
            'rmse': results[best_model_name]['test_rmse'],
            'mae': results[best_model_name]['test_mae']
        }

        quantile_errors = []
        for q in ['Low', 'Medium-Low', 'Medium-High', 'High']:
            subset = bias_analysis[bias_analysis['Quantile'] == q]
            if len(subset) > 0:
                mae = mean_absolute_error(subset['Actual'], subset['Predicted'])
                quantile_errors.append(mae)

        bias_disparity = max(quantile_errors) / min(quantile_errors) if len(quantile_errors) > 0 else 1.0

        bias_metrics = {'disparity': bias_disparity}

        insight = self.ai_engine.generate_comparative_insight(
            model_performance=model_performance,
            bias_metrics=bias_metrics
        )
        print(f"\n  {insight}")

        print("\n\n4. POLICY RECOMMENDATIONS")
        print("-" * 70)

        high_emission_count = len(bias_analysis[bias_analysis['Quantile'] == 'High'])
        avg_error = np.mean(np.abs((self.y_test - test_pred) / self.y_test) * 100)

        policy_rec = self.ai_engine.generate_policy_recommendations(
            high_emission_areas=high_emission_count,
            avg_prediction_error=float(avg_error),
            total_samples=len(self.y_test)
        )
        print(f"\n  {policy_rec}")

        print("\n\n5. SDG 11 IMPACT STATEMENT")
        print("-" * 70)

        emission_reduction_potential = 25.0
        if hasattr(self.model, 'feature_importances_'):
            emission_reduction_potential = min(50.0, self.model.feature_importances_[0] * 100)

        impact = self.ai_engine.generate_sdg11_impact_statement(
            emission_reduction_potential=emission_reduction_potential
        )
        print(f"\n  {impact}")

        print("\n" + "=" * 70)
        print("✓ AI-POWERED RECOMMENDATIONS COMPLETE")
        print("=" * 70)


def main():
    """Main execution function"""
    print("\n" + "=" * 70)
    print("SDG 11: SUSTAINABLE CITIES - CO2 EMISSIONS PREDICTION MODEL")
    print("Machine Learning for Climate Action")
    print("=" * 70)

    # Initialize predictor
    # USAGE: Replace 'your_dataset.csv' with your actual dataset path
    data_path = 'co2_emissions_model.csv'  # Update this with your dataset path

    predictor = CO2EmissionsPredictor(data_path)

    try:
        # Load and explore data
        predictor.load_and_explore_data()

        # Preprocess data
        predictor.preprocess_data()

        # Train models
        results, best_model_name = predictor.train_models()

        # Evaluate model
        predictor.evaluate_model(results, best_model_name)

        # Ethical evaluation
        predictor.ethical_evaluation(results, best_model_name)

        # Generate AI recommendations
        predictor.generate_ai_recommendations(results, best_model_name)

        print("\n" + "=" * 70)
        print("✓ ANALYSIS COMPLETE!")
        print("=" * 70)
        print("\nGenerated files:")
        print("  1. model_evaluation.png - Comprehensive model performance metrics")
        print("  2. ethical_evaluation.png - Fairness, bias, and impact analysis")
        print("\nThis model supports SDG 11 by enabling cities to:")
        print("  • Make data-driven decisions on emission reductions")
        print("  • Identify priority areas for climate action")
        print("  • Track progress toward sustainability goals")
        print("  • Ensure equitable and transparent environmental policies")
        print("=" * 70)

    except FileNotFoundError:
        print("\n✗ ERROR: Dataset file not found!")
        print("\nPlease ensure your dataset is in the same directory")
        print("and update the 'data_path' variable in the main() function.")
        print("\nExpected file format: CSV with CO2 emissions data")
        print("Common columns: Country, Year, CO2_emissions, Population, GDP, etc.")
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        print("\nPlease check your dataset format and try again.")


if __name__ == "__main__":
    main()
