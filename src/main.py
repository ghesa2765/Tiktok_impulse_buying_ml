#!/usr/bin/env python3
"""
TikTok Shop Impulse Buying Behavior Prediction
Quick Start Version - 8 ML Models Comparison
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🚀 TikTok Shop Impulse Buying Analysis")
    print("8 ML Models Comparison Study")
    print("=" * 60)
    
    # Create output directories
    Path("outputs/results").mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("📂 Loading dataset...")
    df = pd.read_excel('data/raw/impulse_buying_raw.xlsx')
    print(f"✅ Data loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    # Create target variable
    print("🎯 Creating target variable...")
    oib_items = ['OIB1', 'OIB2', 'OIB3']
    df['OIB_mean'] = df[oib_items].mean(axis=1)
    df['impulse_buying'] = (df['OIB_mean'] >= 3.0).astype(int)
    
    # Feature engineering
    constructs = {
        'Scarcity': ['SC1', 'SC2', 'SC3', 'SC4'],
        'Serendipity': ['SI1', 'SI2', 'SI3', 'SI4', 'SI5'],
        'Trust': ['TR1', 'TR2', 'TR3', 'TR4', 'TR5'],
        'Hedonic_Motivation': ['HM1', 'HM2', 'HM3'],
        'Social_Influence': ['SL1', 'SL2', 'SL3', 'SL4'],
        'Price_Perception': ['PP1', 'PP2', 'PP3', 'PP4'],
        'Demographics': ['Q1_GENDER', 'Q2_SCHOOL', 'Q3_INCOME']
    }
    
    feature_columns = []
    for construct, items in constructs.items():
        feature_columns.extend(items)
    
    X = df[feature_columns]
    y = df['impulse_buying']
    
    # Dataset overview
    target_dist = y.value_counts()
    print(f"📊 Dataset Overview:")
    print(f"   Features: {len(feature_columns)} items")
    print(f"   Target distribution:")
    for class_val, count in target_dist.items():
        print(f"     Class {class_val}: {count} ({count/len(y)*100:.1f}%)")
    
    # Check for class imbalance
    if len(target_dist) == 2:
        imbalance_ratio = target_dist.iloc[1] / target_dist.iloc[0]
        print(f"   Imbalance ratio: {imbalance_ratio:.1f}:1")
        if imbalance_ratio > 10:
            print("   ⚠️  SEVERE imbalance - using balanced class weights")
    
    # Train-test split
    print("🔧 Preparing data for modeling...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    
    # Handle class imbalance
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    print(f"   Class weights: {class_weight_dict}")
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(
            class_weight=class_weight_dict, 
            max_iter=1000, 
            random_state=42
        ),
        'k-NN': KNeighborsClassifier(n_neighbors=5),
        'SVM (RBF)': SVC(
            class_weight=class_weight_dict, 
            probability=True, 
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            class_weight=class_weight_dict, 
            n_estimators=100, 
            random_state=42
        ),
        'Extra Trees': ExtraTreesClassifier(
            class_weight=class_weight_dict, 
            n_estimators=100, 
            random_state=42
        ),
        'XGBoost': xgb.XGBClassifier(
            eval_metric='logloss', 
            random_state=42
        ),
        'LightGBM': lgb.LGBMClassifier(
            class_weight='balanced', 
            verbose=-1, 
            random_state=42
        ),
        'CatBoost': cb.CatBoostClassifier(
            verbose=False, 
            random_state=42
        )
    }
    
    # Models that need scaling
    scaling_models = ['Logistic Regression', 'k-NN', 'SVM (RBF)']
    
    # Train and evaluate models
    results = {}
    feature_importance = {}
    
    print(f"\n🎯 Training and evaluating {len(models)} models...")
    print("-" * 60)
    
    for name, model in models.items():
        print(f"📈 Training {name}...")
        
        try:
            # Use scaled data for specific models
            X_train_data = X_train_scaled if name in scaling_models else X_train
            X_test_data = X_test_scaled if name in scaling_models else X_test
            
            # Train model
            model.fit(X_train_data, y_train)
            
            # Predictions
            y_pred = model.predict(X_test_data)
            y_pred_proba = model.predict_proba(X_test_data)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate comprehensive metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0
            
            results[name] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'ROC-AUC': roc_auc
            }
            
            # Feature importance for tree-based models
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feature_df = pd.DataFrame({
                    'feature': feature_columns,
                    'importance': importances
                }).sort_values('importance', ascending=False)
                feature_importance[name] = feature_df.head(10)
            
            print(f"   ✅ ROC-AUC: {roc_auc:.4f} | Accuracy: {accuracy:.4f} | F1: {f1:.4f}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            results[name] = {
                'Accuracy': 0, 'Precision': 0, 'Recall': 0, 
                'F1-Score': 0, 'ROC-AUC': 0
            }
    
    # Results analysis
    print(f"\n🏆 FINAL MODEL RANKING:")
    print("=" * 70)
    
    # Sort by ROC-AUC
    sorted_results = sorted(results.items(), key=lambda x: x[1]['ROC-AUC'], reverse=True)
    
    for rank, (model_name, metrics) in enumerate(sorted_results, 1):
        print(f"{rank:2d}. {model_name:18s} | "
              f"ROC-AUC: {metrics['ROC-AUC']:.4f} | "
              f"Accuracy: {metrics['Accuracy']:.4f} | "
              f"F1: {metrics['F1-Score']:.4f} | "
              f"Precision: {metrics['Precision']:.4f}")
    
    # Best model details
    best_model, best_metrics = sorted_results[0]
    print(f"\n🥇 CHAMPION MODEL: {best_model}")
    print(f"   🎯 ROC-AUC: {best_metrics['ROC-AUC']:.4f}")
    print(f"   🎯 Accuracy: {best_metrics['Accuracy']:.4f}")
    print(f"   🎯 Precision: {best_metrics['Precision']:.4f}")
    print(f"   🎯 Recall: {best_metrics['Recall']:.4f}")
    print(f"   🎯 F1-Score: {best_metrics['F1-Score']:.4f}")
    
    # Feature importance analysis
    if feature_importance:
        print(f"\n🔍 FEATURE IMPORTANCE ANALYSIS:")
        print("-" * 50)
        
        for model_name, importance_df in feature_importance.items():
            print(f"\n{model_name} - Top 5 Features:")
            for idx, row in importance_df.head().iterrows():
                print(f"   {row['feature']:20s}: {row['importance']:.4f}")
    
    # Save results
    print(f"\n💾 Saving results...")
    
    # Save performance metrics
    results_df = pd.DataFrame(results).T
    results_df.to_excel('outputs/results/model_performance.xlsx')
    print(f"   ✅ Performance metrics: outputs/results/model_performance.xlsx")
    
    # Save feature importance
    if feature_importance:
        with pd.ExcelWriter('outputs/results/feature_importance.xlsx') as writer:
            for model_name, importance_df in feature_importance.items():
                sheet_name = model_name.replace(' ', '_').replace('(', '').replace(')', '')[:31]
                importance_df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"   ✅ Feature importance: outputs/results/feature_importance.xlsx")
    
    # Generate summary report
    summary = f"""# TikTok Shop Impulse Buying Prediction - Research Summary

## 🎯 Research Objective
Machine Learning comparison study for predicting impulse buying behavior on TikTok Shop platform using Vietnam dataset.

## 📊 Dataset Overview
- **Samples**: {len(df)} respondents  
- **Features**: {len(feature_columns)} items (28 constructs + 3 demographics)
- **Target**: Binary impulse buying behavior
- **Class Distribution**: Class 0: {target_dist[0]} ({target_dist[0]/len(df)*100:.1f}%), Class 1: {target_dist[1]} ({target_dist[1]/len(df)*100:.1f}%)

## 🏆 Model Performance Results
| Rank | Model | ROC-AUC | Accuracy | F1-Score | Precision |
|------|-------|---------|----------|----------|-----------|
"""
    
    for rank, (model_name, metrics) in enumerate(sorted_results, 1):
        summary += f"| {rank} | {model_name} | {metrics['ROC-AUC']:.4f} | {metrics['Accuracy']:.4f} | {metrics['F1-Score']:.4f} | {metrics['Precision']:.4f} |\n"
    
    summary += f"""
## 🥇 Best Performing Model: {best_model}
- **ROC-AUC**: {best_metrics['ROC-AUC']:.4f}
- **Accuracy**: {best_metrics['Accuracy']:.4f}
- **Business Interpretation**: {best_metrics['Accuracy']:.1%} correct predictions

## 💡 Business Recommendations
1. **Deploy {best_model}** for production impulse buying prediction
2. **Expected Performance**: {best_metrics['Accuracy']:.1%} accuracy on new customers
3. **Implementation**: Integrate with TikTok Shop marketing automation
4. **Monitoring**: Track performance weekly, retrain monthly with new data

## 🔄 Next Steps
- A/B testing against current targeting methods
- Feature engineering for performance improvement
- Cross-platform validation (Shopee, Lazada)
- Real-time prediction pipeline development

---
*Generated by TikTok Shop ML Analysis Pipeline*
*Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    with open('outputs/reports/research_summary.md', 'w') as f:
        f.write(summary)
    print(f"   ✅ Summary report: outputs/reports/research_summary.md")
    
    print(f"\n✅ Analysis completed successfully!")
    print(f"🚀 Ready for production deployment!")

if __name__ == "__main__":
    main()#!/usr/bin/env python3
"""
TikTok Shop Impulse Buying Behavior Prediction
Quick Start Version - 8 ML Models Comparison
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🚀 TikTok Shop Impulse Buying Analysis")
    print("8 ML Models Comparison Study")
    print("=" * 60)
    
    # Create output directories
    Path("outputs/results").mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("📂 Loading dataset...")
    df = pd.read_excel('data/raw/impulse_buying_raw.xlsx')
    print(f"✅ Data loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    # Create target variable
    print("🎯 Creating target variable...")
    oib_items = ['OIB1', 'OIB2', 'OIB3']
    df['OIB_mean'] = df[oib_items].mean(axis=1)
    df['impulse_buying'] = (df['OIB_mean'] >= 3.0).astype(int)
    
    # Feature engineering
    constructs = {
        'Scarcity': ['SC1', 'SC2', 'SC3', 'SC4'],
        'Serendipity': ['SI1', 'SI2', 'SI3', 'SI4', 'SI5'],
        'Trust': ['TR1', 'TR2', 'TR3', 'TR4', 'TR5'],
        'Hedonic_Motivation': ['HM1', 'HM2', 'HM3'],
        'Social_Influence': ['SL1', 'SL2', 'SL3', 'SL4'],
        'Price_Perception': ['PP1', 'PP2', 'PP3', 'PP4'],
        'Demographics': ['Q1_GENDER', 'Q2_SCHOOL', 'Q3_INCOME']
    }
    
    feature_columns = []
    for construct, items in constructs.items():
        feature_columns.extend(items)
    
    X = df[feature_columns]
    y = df['impulse_buying']
    
    # Dataset overview
    target_dist = y.value_counts()
    print(f"📊 Dataset Overview:")
    print(f"   Features: {len(feature_columns)} items")
    print(f"   Target distribution:")
    for class_val, count in target_dist.items():
        print(f"     Class {class_val}: {count} ({count/len(y)*100:.1f}%)")
    
    # Check for class imbalance
    if len(target_dist) == 2:
        imbalance_ratio = target_dist.iloc[1] / target_dist.iloc[0]
        print(f"   Imbalance ratio: {imbalance_ratio:.1f}:1")
        if imbalance_ratio > 10:
            print("   ⚠️  SEVERE imbalance - using balanced class weights")
    
    # Train-test split
    print("🔧 Preparing data for modeling...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    
    # Handle class imbalance
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    print(f"   Class weights: {class_weight_dict}")
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(
            class_weight=class_weight_dict, 
            max_iter=1000, 
            random_state=42
        ),
        'k-NN': KNeighborsClassifier(n_neighbors=5),
        'SVM (RBF)': SVC(
            class_weight=class_weight_dict, 
            probability=True, 
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            class_weight=class_weight_dict, 
            n_estimators=100, 
            random_state=42
        ),
        'Extra Trees': ExtraTreesClassifier(
            class_weight=class_weight_dict, 
            n_estimators=100, 
            random_state=42
        ),
        'XGBoost': xgb.XGBClassifier(
            eval_metric='logloss', 
            random_state=42
        ),
        'LightGBM': lgb.LGBMClassifier(
            class_weight='balanced', 
            verbose=-1, 
            random_state=42
        ),
        'CatBoost': cb.CatBoostClassifier(
            verbose=False, 
            random_state=42
        )
    }
    
    # Models that need scaling
    scaling_models = ['Logistic Regression', 'k-NN', 'SVM (RBF)']
    
    # Train and evaluate models
    results = {}
    feature_importance = {}
    
    print(f"\n🎯 Training and evaluating {len(models)} models...")
    print("-" * 60)
    
    for name, model in models.items():
        print(f"📈 Training {name}...")
        
        try:
            # Use scaled data for specific models
            X_train_data = X_train_scaled if name in scaling_models else X_train
            X_test_data = X_test_scaled if name in scaling_models else X_test
            
            # Train model
            model.fit(X_train_data, y_train)
            
            # Predictions
            y_pred = model.predict(X_test_data)
            y_pred_proba = model.predict_proba(X_test_data)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate comprehensive metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0
            
            results[name] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'ROC-AUC': roc_auc
            }
            
            # Feature importance for tree-based models
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                feature_df = pd.DataFrame({
                    'feature': feature_columns,
                    'importance': importances
                }).sort_values('importance', ascending=False)
                feature_importance[name] = feature_df.head(10)
            
            print(f"   ✅ ROC-AUC: {roc_auc:.4f} | Accuracy: {accuracy:.4f} | F1: {f1:.4f}")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
            results[name] = {
                'Accuracy': 0, 'Precision': 0, 'Recall': 0, 
                'F1-Score': 0, 'ROC-AUC': 0
            }
    
    # Results analysis
    print(f"\n🏆 FINAL MODEL RANKING:")
    print("=" * 70)
    
    # Sort by ROC-AUC
    sorted_results = sorted(results.items(), key=lambda x: x[1]['ROC-AUC'], reverse=True)
    
    for rank, (model_name, metrics) in enumerate(sorted_results, 1):
        print(f"{rank:2d}. {model_name:18s} | "
              f"ROC-AUC: {metrics['ROC-AUC']:.4f} | "
              f"Accuracy: {metrics['Accuracy']:.4f} | "
              f"F1: {metrics['F1-Score']:.4f} | "
              f"Precision: {metrics['Precision']:.4f}")
    
    # Best model details
    best_model, best_metrics = sorted_results[0]
    print(f"\n🥇 CHAMPION MODEL: {best_model}")
    print(f"   🎯 ROC-AUC: {best_metrics['ROC-AUC']:.4f}")
    print(f"   🎯 Accuracy: {best_metrics['Accuracy']:.4f}")
    print(f"   🎯 Precision: {best_metrics['Precision']:.4f}")
    print(f"   🎯 Recall: {best_metrics['Recall']:.4f}")
    print(f"   🎯 F1-Score: {best_metrics['F1-Score']:.4f}")
    
    # Feature importance analysis
    if feature_importance:
        print(f"\n🔍 FEATURE IMPORTANCE ANALYSIS:")
        print("-" * 50)
        
        for model_name, importance_df in feature_importance.items():
            print(f"\n{model_name} - Top 5 Features:")
            for idx, row in importance_df.head().iterrows():
                print(f"   {row['feature']:20s}: {row['importance']:.4f}")
    
    # Save results
    print(f"\n💾 Saving results...")
    
    # Save performance metrics
    results_df = pd.DataFrame(results).T
    results_df.to_excel('outputs/results/model_performance.xlsx')
    print(f"   ✅ Performance metrics: outputs/results/model_performance.xlsx")
    
    # Save feature importance
    if feature_importance:
        with pd.ExcelWriter('outputs/results/feature_importance.xlsx') as writer:
            for model_name, importance_df in feature_importance.items():
                sheet_name = model_name.replace(' ', '_').replace('(', '').replace(')', '')[:31]
                importance_df.to_excel(writer, sheet_name=sheet_name, index=False)
        print(f"   ✅ Feature importance: outputs/results/feature_importance.xlsx")
    
    # Generate summary report
    summary = f"""# TikTok Shop Impulse Buying Prediction - Research Summary

## 🎯 Research Objective
Machine Learning comparison study for predicting impulse buying behavior on TikTok Shop platform using Vietnam dataset.

## 📊 Dataset Overview
- **Samples**: {len(df)} respondents  
- **Features**: {len(feature_columns)} items (28 constructs + 3 demographics)
- **Target**: Binary impulse buying behavior
- **Class Distribution**: Class 0: {target_dist[0]} ({target_dist[0]/len(df)*100:.1f}%), Class 1: {target_dist[1]} ({target_dist[1]/len(df)*100:.1f}%)

## 🏆 Model Performance Results
| Rank | Model | ROC-AUC | Accuracy | F1-Score | Precision |
|------|-------|---------|----------|----------|-----------|
"""
    
    for rank, (model_name, metrics) in enumerate(sorted_results, 1):
        summary += f"| {rank} | {model_name} | {metrics['ROC-AUC']:.4f} | {metrics['Accuracy']:.4f} | {metrics['F1-Score']:.4f} | {metrics['Precision']:.4f} |\n"
    
    summary += f"""
## 🥇 Best Performing Model: {best_model}
- **ROC-AUC**: {best_metrics['ROC-AUC']:.4f}
- **Accuracy**: {best_metrics['Accuracy']:.4f}
- **Business Interpretation**: {best_metrics['Accuracy']:.1%} correct predictions

## 💡 Business Recommendations
1. **Deploy {best_model}** for production impulse buying prediction
2. **Expected Performance**: {best_metrics['Accuracy']:.1%} accuracy on new customers
3. **Implementation**: Integrate with TikTok Shop marketing automation
4. **Monitoring**: Track performance weekly, retrain monthly with new data

## 🔄 Next Steps
- A/B testing against current targeting methods
- Feature engineering for performance improvement
- Cross-platform validation (Shopee, Lazada)
- Real-time prediction pipeline development

---
*Generated by TikTok Shop ML Analysis Pipeline*
*Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    with open('outputs/reports/research_summary.md', 'w') as f:
        f.write(summary)
    print(f"   ✅ Summary report: outputs/reports/research_summary.md")
    
    print(f"\n✅ Analysis completed successfully!")
    print(f"🚀 Ready for production deployment!")

if __name__ == "__main__":
    main()
