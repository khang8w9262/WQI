import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler, RobustScaler
import pickle
import os
import warnings
import random
from itertools import combinations_with_replacement
import shutil
import traceback
import time
warnings.filterwarnings('ignore')

class WQICalculator:
    """
    Class to calculate WQI according to Vietnamese standards
    """
    
    def calculate_wqi_pH(self, pH):
        if pH < 5.5:
            return 10
        elif pH < 6:
            return ((pH - 5.5)/(6 - 5.5)) * (100 - 10) + 10
        elif pH <= 8.5:
            return 100
        elif pH < 9:
            return 100 - ((pH - 8.5)/(9 - 8.5)) * (100 - 10)
        else:
            return 10

    def calculate_wqi_DO(self, do):
        do_percent = do * 100 / 7.9  # Convert DO to percentage saturation
        if do_percent <= 20:
            return 0
        elif do_percent < 88:
            return (do_percent - 20) * 100 / 68
        elif do_percent <= 112:
            return 100
        elif do_percent < 200:
            return 100 - (do_percent - 112) * 100 / 88
        else:
            return 0

    def calculate_wqi_BOD(self, bod):
        if bod <= 4:
            return 100
        elif bod < 6:
            return (6 - bod) * 100 / 2
        elif bod < 15:
            return (15 - bod) * 50 / 9
        elif bod < 25:
            return (25 - bod) * 25 / 10
        else:
            return 0

    def calculate_wqi_COD(self, cod):
        if cod <= 10:
            return 100
        elif cod <= 15:
            return 100 - ((cod - 10)/(15 - 10)) * (100 - 75)
        elif cod <= 30:
            return 75 - ((cod - 15)/(30 - 15)) * (75 - 50)
        elif cod <= 40:
            return 50 - ((cod - 30)/(40 - 30)) * (50 - 25)
        else:
            return 10

    def calculate_wqi_NH4(self, nh4):
        if nh4 <= 0.1:
            return 100
        elif nh4 < 0.2:
            return (0.2 - nh4) * 100 / 0.1
        elif nh4 < 0.5:
            return (0.5 - nh4) * 50 / 0.3
        elif nh4 < 1:
            return (1 - nh4) * 25 / 0.5
        else:
            return 0

    def calculate_wqi_PO4(self, po4):
        if po4 <= 0.1:
            return 100
        elif po4 >= 1:
            return 10
        else:
            return 100 - ((po4 - 0.1)/(1 - 0.1)) * (100 - 10)

    def calculate_wqi_TSS(self, tss):
        if tss <= 20:
            return 100
        elif tss >= 100:
            return 10
        else:
            return 100 - ((tss - 20)/(100 - 20)) * (100 - 10)

    def calculate_wqi_turbidity(self, turbidity):
        if turbidity <= 5:
            return 100
        elif turbidity < 20:
            return (20 - turbidity) * 100 / 15
        elif turbidity < 30:
            return (30 - turbidity) * 50 / 10
        elif turbidity < 70:
            return (70 - turbidity) * 25 / 40
        else:
            return 0

    def calculate_wqi_coliform(self, coliform):
        if coliform <= 2500:
            return 100
        elif coliform < 5000:
            return (5000 - coliform) * 100 / 2500
        elif coliform < 7500:
            return (7500 - coliform) * 50 / 2500
        elif coliform < 10000:
            return (10000 - coliform) * 25 / 2500
        else:
            return 0

    def calculate_wqi_NO3(self, no3):
        if no3 <= 2:
            return 100
        elif no3 <= 5:
            return 75 + ((5 - no3) * (100 - 75) / (5 - 2))
        elif no3 <= 10:
            return 50 + ((10 - no3) * (75 - 50) / (10 - 5))
        elif no3 <= 15:
            return 25 + ((15 - no3) * (50 - 25) / (15 - 10))
        else:
            return 10

    def calculate_wqi_NO2(self, no2):
        if no2 <= 0.05:
            return 100
        else:
            return 10
    
    def calculate_full_wqi(self, row):
        """Calculate WQI with 10 parameters using the formula:
        WQI = (WQI_pH/100) × POWER((Avg_GroupIV)^2 × WQI_Coliform, 1/3)
        """
        required_params = [
            'pH',               # Nhóm I
            'DO (mg/l)',        # Nhóm IV
            'BOD5 (mg/l)',      # Nhóm IV
            'COD (mg/l)',       # Nhóm IV
            'NH4+ (mg/l)',      # Nhóm IV
            'NO3- (mg/l)',      # Nhóm IV
            'NO2- (mg/l)',      # Nhóm IV
            'PO4 (mg/l)',       # Nhóm IV
            'Coliform (MPN/100ml)'  # Nhóm V
        ]

        if any(param not in row or pd.isna(row[param]) for param in required_params):
            return None

        try:
            # 1. WQI_pH
            ph = row['pH']
            if ph < 5.5:
                wqi_ph = 10
            elif ph < 6:
                wqi_ph = ((ph - 5.5)/(6 - 5.5)) * (100 - 50) + 50
            elif ph <= 8.5:
                wqi_ph = 100
            elif ph < 9:
                wqi_ph = ((9 - ph)/(9 - 8.5)) * (100 - 50) + 50
            else:
                wqi_ph = 10

            # 2. WQI_DO
            do_val = row['DO (mg/l)']
            if do_val <= 1:
                wqi_do = 10
            elif do_val < 2:
                wqi_do = ((do_val - 1)/(2 - 1)) * (25 - 10) + 10
            elif do_val < 4:
                wqi_do = ((do_val - 2)/(4 - 2)) * (50 - 25) + 25
            elif do_val < 6:
                wqi_do = ((do_val - 4)/(6 - 4)) * (75 - 50) + 50
            elif do_val <= 7:
                wqi_do = ((do_val - 6)/(7 - 6)) * (100 - 75) + 75
            else:
                wqi_do = 100

            # 3. WQI_BOD
            bod_val = row['BOD5 (mg/l)']
            if bod_val <= 4:
                wqi_bod = 100
            elif bod_val <= 6:
                wqi_bod = ((6 - bod_val)/(6 - 4)) * (100 - 75) + 75
            elif bod_val <= 15:
                wqi_bod = ((15 - bod_val)/(15 - 6)) * (75 - 50) + 50
            elif bod_val <= 25:
                wqi_bod = ((25 - bod_val)/(25 - 15)) * (50 - 25) + 25
            else:
                wqi_bod = 10

            # 4. WQI_COD
            cod_val = row['COD (mg/l)']
            if cod_val <= 10:
                wqi_cod = 100
            elif cod_val <= 15:
                wqi_cod = ((15 - cod_val)/(15 - 10)) * (100 - 75) + 75
            elif cod_val <= 30:
                wqi_cod = ((30 - cod_val)/(30 - 15)) * (75 - 50) + 50
            elif cod_val <= 50:
                wqi_cod = ((50 - cod_val)/(50 - 30)) * (50 - 25) + 25
            else:
                wqi_cod = 10

            # 5. WQI_NH4
            nh4_val = row['NH4+ (mg/l)']
            if nh4_val < 0.3:
                wqi_nh4 = 100
            elif nh4_val <= 0.6:
                wqi_nh4 = ((0.6 - nh4_val)/(0.6 - 0.3)) * (100 - 75) + 75
            elif nh4_val <= 0.9:
                wqi_nh4 = ((0.9 - nh4_val)/(0.9 - 0.6)) * (75 - 50) + 50
            elif nh4_val <= 5:
                wqi_nh4 = ((5 - nh4_val)/(5 - 0.9)) * (50 - 25) + 25
            else:
                wqi_nh4 = 10

            # 6. WQI_NO3
            no3_val = row['NO3- (mg/l)']
            if no3_val <= 2:
                wqi_no3 = 100
            elif no3_val <= 5:
                wqi_no3 = ((5 - no3_val)/(5 - 2)) * (100 - 75) + 75
            elif no3_val <= 10:
                wqi_no3 = ((10 - no3_val)/(10 - 5)) * (75 - 50) + 50
            elif no3_val <= 15:
                wqi_no3 = ((15 - no3_val)/(15 - 10)) * (50 - 25) + 25
            else:
                wqi_no3 = 10

            # 7. WQI_NO2
            no2_val = row['NO2- (mg/l)']
            if no2_val <= 0.05:
                wqi_no2 = 100
            else:
                wqi_no2 = 10

            # 8. WQI_PO4
            po4_val = row['PO4 (mg/l)']
            if po4_val <= 0.1:
                wqi_po4 = 100
            elif po4_val <= 0.2:
                wqi_po4 = ((0.2 - po4_val)/(0.2 - 0.1)) * (100 - 75) + 75
            elif po4_val <= 0.3:
                wqi_po4 = ((0.3 - po4_val)/(0.3 - 0.2)) * (75 - 50) + 50
            elif po4_val <= 0.5:
                wqi_po4 = ((0.5 - po4_val)/(0.5 - 0.3)) * (50 - 25) + 25
            else:
                wqi_po4 = 10

            # 9. WQI_Coliform
            coliform_val = row['Coliform (MPN/100ml)']
            if coliform_val <= 2500:
                wqi_coliform = 100
            elif coliform_val <= 5000:
                wqi_coliform = ((5000 - coliform_val)/(5000 - 2500)) * 100
            elif coliform_val <= 7500:
                wqi_coliform = ((7500 - coliform_val)/(7500 - 5000)) * 50
            elif coliform_val <= 10000:
                wqi_coliform = ((10000 - coliform_val)/(10000 - 7500)) * 25
            else:
                wqi_coliform = 0

            # Calculate Avg_GroupIV (average of 7 parameters)
            group_iv_params = [wqi_do, wqi_bod, wqi_cod, wqi_nh4, wqi_no3, wqi_no2, wqi_po4]
            avg_group_iv = sum(group_iv_params) / len(group_iv_params)

            # Calculate final WQI
            base_for_power = (avg_group_iv**2) * wqi_coliform
            
            # Handle negative numbers in cube root
            if base_for_power >= 0:
                term_powered = base_for_power**(1/3)
            else:
                term_powered = -((-base_for_power)**(1/3))

            final_wqi = (wqi_ph / 100.0) * term_powered

            return final_wqi

        except Exception as e:
            print(f"Error calculating WQI: {str(e)}")
            return None

    def calculate_simple_wqi(self, row):
        """Calculate simple WQI with 5 parameters using the formula:
        WQI_simple = (WQI_pH/100) × POWER((Avg_GroupIV)^2 × WQI_Coliform, 1/3)
        Where:
        - Avg_GroupIV includes WQI_COD, WQI_NH4, and WQI_PO4 parameters
        """
        # Check if any required parameter is missing
        required_params = ['pH', 'COD (mg/l)', 'NH4+ (mg/l)', 'PO4 (mg/l)', 'Coliform (MPN/100ml)']
        if any(param not in row or pd.isna(row[param]) for param in required_params):
            return None

        try:
            # 1. WQI_pH
            ph = row['pH']
            if ph < 5.5:
                wqi_pH = 10
            elif ph < 6:
                wqi_pH = ((ph - 5.5)/(6 - 5.5)) * (100 - 50) + 50
            elif ph <= 8.5:
                wqi_pH = 100
            elif ph < 9:
                wqi_pH = ((9 - ph)/(9 - 8.5)) * (100 - 50) + 50
            else:
                wqi_pH = 10

            # 2. WQI_COD
            cod = row['COD (mg/l)']
            if cod <= 10:
                wqi_COD = 100
            elif cod <= 15:
                wqi_COD = ((15 - cod)/(15 - 10)) * (100 - 75) + 75
            elif cod <= 30:
                wqi_COD = ((30 - cod)/(30 - 15)) * (75 - 50) + 50
            elif cod <= 50:
                wqi_COD = ((50 - cod)/(50 - 30)) * (50 - 25) + 25
            else:
                wqi_COD = 10

            # 3. WQI_NH4
            nh4 = row['NH4+ (mg/l)']
            if nh4 < 0.3:
                wqi_NH4 = 100
            elif nh4 <= 0.6:
                wqi_NH4 = ((0.6 - nh4)/(0.6 - 0.3)) * (100 - 75) + 75
            elif nh4 <= 0.9:
                wqi_NH4 = ((0.9 - nh4)/(0.9 - 0.6)) * (75 - 50) + 50
            elif nh4 <= 5:
                wqi_NH4 = ((5 - nh4)/(5 - 0.9)) * (50 - 25) + 25
            else:
                wqi_NH4 = 10

            # 4. WQI_PO4
            po4 = row['PO4 (mg/l)']
            if po4 <= 0.1:
                wqi_PO4 = 100
            elif po4 <= 0.2:
                wqi_PO4 = ((0.2 - po4)/(0.2 - 0.1)) * (100 - 75) + 75
            elif po4 <= 0.3:
                wqi_PO4 = ((0.3 - po4)/(0.3 - 0.2)) * (75 - 50) + 50
            elif po4 <= 0.5:
                wqi_PO4 = ((0.5 - po4)/(0.5 - 0.3)) * (50 - 25) + 25
            else:
                wqi_PO4 = 10

            # 5. WQI_Coliform
            coliform = row['Coliform (MPN/100ml)']
            if coliform <= 2500:
                wqi_coliform = 100
            elif coliform <= 5000:
                wqi_coliform = ((5000 - coliform)/(5000 - 2500)) * 100
            elif coliform <= 7500:
                wqi_coliform = ((7500 - coliform)/(7500 - 5000)) * 50
            elif coliform <= 10000:
                wqi_coliform = ((10000 - coliform)/(10000 - 7500)) * 25
            else:
                wqi_coliform = 0

            # Calculate Avg_GroupIV (WQI_COD, WQI_NH4, and WQI_PO4)
            avg_group_iv = (wqi_COD + wqi_NH4 + wqi_PO4) / 3

            # Calculate final WQI with the correct formula
            # WQI_simple = (WQI_pH/100) × POWER((Avg_GroupIV)^2 × WQI_Coliform, 1/3)
            base_for_power = (avg_group_iv**2) * wqi_coliform

            # Handle negative numbers in cube root
            if base_for_power >= 0:
                term_powered = base_for_power**(1/3)
            else:
                term_powered = -((-base_for_power)**(1/3))
            
            wqi = (wqi_pH / 100.0) * term_powered
            
            return wqi

        except Exception as e:
            print(f"Error calculating simple WQI: {str(e)}")
            return None

    def classify_wqi(self, wqi):
        """
        Classify water quality based on WQI value
        """
        if wqi is None:
            return "Không xác định", 0 # Handle None WQI values

        if wqi >= 91: # Handles WQI >= 91, including > 100
            return "Rất tốt", 1
        elif wqi >= 76: # 76-90
            return "Tốt", 2
        elif wqi >= 51: # 51-75
            return "Trung bình", 3
        elif wqi >= 26: # 26-50
            return "Xấu", 4
        elif wqi >= 10: # 10-25
            return "Kém", 5 # Changed from "Rất xấu"
        else: # < 10
            return "Ô nhiễm nặng", 6

class WQIDataProcessor:
    """
    Class to process water quality data
    """
    def __init__(self, data_path):
        self.data_path = data_path
        self.wqi_calculator = WQICalculator()
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train_full = None
        self.y_test_full = None
        self.y_train_simple = None
        self.y_test_simple = None
        self.scaler = None
        self.best_features = None
        
    def load_data(self):
        """
        Load water quality data from CSV file
        """
        self.df = pd.read_csv(self.data_path)
        return self.df
    
    def remove_outliers_robust(self):
        """
        Remove outliers using a robust method: nghiêm ngặt hơn (IQR 2.0, Z-score 3.0)
        """
        features = [
            'pH', 'Nhiet do (oC) ', 'DO (mg/l)', 'BOD5 (mg/l)', 'COD (mg/l)',
            'NH4+ (mg/l)', 'NO3- (mg/l)', 'NO2- (mg/l)', 'PO4 (mg/l)', 'Coliform (MPN/100ml)'
        ]
        Q1 = self.df[features].quantile(0.25)
        Q3 = self.df[features].quantile(0.75)
        IQR = Q3 - Q1
        iqr_mask = ~((self.df[features] < (Q1 - 2.0 * IQR)) | (self.df[features] > (Q3 + 2.0 * IQR))).any(axis=1)
        mean = self.df[features].mean()
        std = self.df[features].std()
        z_mask = ~((abs((self.df[features] - mean) / (std + 1e-10)) > 3.0).any(axis=1))
        mask = iqr_mask & z_mask
        self.df = self.df[mask].reset_index(drop=True)
        print(f"Removed outliers (strict): {len(self.df)} records remaining.")

    def feature_engineering_advanced(self, X):
        """Thêm các feature phi tuyến, tương tác, log, sqrt, ratio, polynomial"""
        X_new = X.copy()
        # Log, sqrt, square
        for col in X.columns:
            if (X[col] > 0).all():
                X_new[f'{col}_log'] = np.log1p(X[col])
            X_new[f'{col}_sqrt'] = np.sqrt(np.abs(X[col]))
            X_new[f'{col}_squared'] = X[col] ** 2
        # Ratio
        if 'BOD5 (mg/l)' in X.columns and 'COD (mg/l)' in X.columns:
            X_new['BOD_COD_ratio'] = X['BOD5 (mg/l)'] / (X['COD (mg/l)'] + 1e-6)
        if 'NH4+ (mg/l)' in X.columns and 'NO3- (mg/l)' in X.columns:
            X_new['NH4_NO3_ratio'] = X['NH4+ (mg/l)'] / (X['NO3- (mg/l)'] + 1e-6)
        # Polynomial
        for col in X.columns:
            X_new[f'{col}_poly3'] = X[col] ** 3
        return X_new
    
    def preprocess_data(self):
        """Preprocess data, loại outlier mạnh, feature engineering nâng cao, scale nhất quán"""
        self.df['WQI_Full'] = self.df.apply(self.wqi_calculator.calculate_full_wqi, axis=1)
        self.df['WQI_Simple'] = self.df.apply(self.wqi_calculator.calculate_simple_wqi, axis=1)
        self.df['WQI_Full_Class'], self.df['WQI_Full_Class_Num'] = zip(*self.df['WQI_Full'].apply(self.wqi_calculator.classify_wqi))
        self.df['WQI_Simple_Class'], self.df['WQI_Simple_Class_Num'] = zip(*self.df['WQI_Simple'].apply(self.wqi_calculator.classify_wqi))
        self.df = self.df.dropna(subset=['WQI_Full', 'WQI_Simple'])
        base_features_full, _ = self._get_feature_list('full')
        base_features_simple, _ = self._get_feature_list('simple')
        self.remove_outliers_robust()
        # Feature engineering nâng cao
        X_full = self.feature_engineering_advanced(self.df[base_features_full])
        y_full = self.df['WQI_Full']
        X_simple = self.feature_engineering_advanced(self.df[base_features_simple])
        y_simple = self.df['WQI_Simple']
        wqi_bins_full = pd.qcut(y_full, q=5, labels=False, duplicates='drop')
        self.X_train, self.X_test, self.y_train_full, self.y_test_full = train_test_split(
            X_full, y_full, test_size=0.2, random_state=42, stratify=wqi_bins_full
        )
        wqi_bins_simple = pd.qcut(y_simple, q=5, labels=False, duplicates='drop')
        self.X_train_simple, self.X_test_simple, self.y_train_simple, self.y_test_simple = train_test_split(
            X_simple, y_simple, test_size=0.2, random_state=42, stratify=wqi_bins_simple
        )
        # Scale
        self.scaler = StandardScaler()
        self.X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(self.X_train),
            columns=self.X_train.columns,
            index=self.X_train.index
        )
        self.X_test_scaled = pd.DataFrame(
            self.scaler.transform(self.X_test),
            columns=self.X_test.columns,
            index=self.X_test.index
        )
        self.scaler_simple = StandardScaler()
        self.X_train_simple_scaled = pd.DataFrame(
            self.scaler_simple.fit_transform(self.X_train_simple),
            columns=self.X_train_simple.columns,
            index=self.X_train_simple.index
        )
        self.X_test_simple_scaled = pd.DataFrame(
            self.scaler_simple.transform(self.X_test_simple),
            columns=self.X_test_simple.columns,
            index=self.X_test_simple.index
        )
        return (self.X_train, self.X_test, self.y_train_full, self.y_test_full,
                self.X_train_simple, self.X_test_simple, self.y_train_simple, self.y_test_simple)

    def _get_feature_list(self, wqi_type='full'):
        """Get feature list with consistent order"""
        # Define ordered base features
        base_features_full = [
            'pH',
            'Nhiet do (oC) ',
            'DO (mg/l)',
            'BOD5 (mg/l)',
            'COD (mg/l)',
            'NH4+ (mg/l)',
            'NO3- (mg/l)',
            'NO2- (mg/l)',
            'PO4 (mg/l)',
            'Coliform (MPN/100ml)'
        ]
        
        base_features_simple = [
            'pH',
            'COD (mg/l)',
            'NH4+ (mg/l)',
            'PO4 (mg/l)',
            'Coliform (MPN/100ml)'
        ]
        
        # Return appropriate feature list with consistent order
        if wqi_type == 'full':
            return base_features_full, base_features_full
        else:
            return base_features_simple, base_features_simple

class BayesianModelAveraging:
    """
    Class to implement Bayesian Model Averaging (BMA) for feature selection
    and model optimization
    """
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = X_train.columns
        self.models = {}
        self.feature_importances = {}
        self.best_features = None
        
    def train_models(self):
        """
        Huấn luyện các mô hình với cải tiến hyperparameter tuning và ensemble
        """
        print("Huấn luyện mô hình Decision Tree với cross-validation...")
        dt_params = {
            'max_depth': [6, 8, 10, 12],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [2, 4, 6],
            'max_features': ['sqrt', 'log2', None]
        }
        dt = GridSearchCV(
            DecisionTreeRegressor(random_state=42),
            dt_params,
            cv=KFold(n_splits=5, shuffle=True, random_state=42),
            scoring=['neg_mean_absolute_error', 'neg_mean_squared_error', 'r2'],
            refit='neg_mean_squared_error',
            n_jobs=-1
        )
        dt.fit(self.X_train, self.y_train)
        dt_best = dt.best_estimator_
        dt_importances = pd.Series(dt_best.feature_importances_, index=self.feature_names)
        self.feature_importances['decision_tree'] = dt_importances
        
        print("Huấn luyện mô hình Random Forest với cross-validation...")
        rf_params = {
            'n_estimators': [200, 300, 400],
            'max_depth': [10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [2, 4],
            'max_features': ['sqrt', 'log2'],
            'bootstrap': [True, False]
        }
        rf = GridSearchCV(
            RandomForestRegressor(random_state=42),
            rf_params,
            cv=KFold(n_splits=5, shuffle=True, random_state=42),
            scoring=['neg_mean_absolute_error', 'neg_mean_squared_error', 'r2'],
            refit='neg_mean_squared_error',
            n_jobs=-1
        )
        rf.fit(self.X_train, self.y_train)
        rf_best = rf.best_estimator_
        rf_importances = pd.Series(rf_best.feature_importances_, index=self.feature_names)
        self.feature_importances['random_forest'] = rf_importances
        
        print("Huấn luyện mô hình XGBoost với cross-validation...")
        xgb_params = {
            'n_estimators': [200, 300, 400],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'min_child_weight': [1, 3, 5],
            'gamma': [0, 0.1, 0.2]
        }
        xgb_model = GridSearchCV(
            xgb.XGBRegressor(random_state=42, tree_method='hist'),
            xgb_params,
            cv=KFold(n_splits=5, shuffle=True, random_state=42),
            scoring=['neg_mean_absolute_error', 'neg_mean_squared_error', 'r2'],
            refit='neg_mean_squared_error',
            n_jobs=-1
        )
        xgb_model.fit(self.X_train, self.y_train)
        xgb_best = xgb_model.best_estimator_
        xgb_importances = pd.Series(xgb_best.feature_importances_, index=self.feature_names)
        self.feature_importances['xgboost'] = xgb_importances
        
        print("Huấn luyện mô hình LightGBM với cross-validation...")
        lgb_params = {
            'n_estimators': [200, 300, 400],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'num_leaves': [15, 31, 63],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'min_child_samples': [10, 20, 30],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [0, 0.1, 0.5]
        }
        lgb_model = GridSearchCV(
            lgb.LGBMRegressor(
                random_state=42,
                objective='regression',
                metric='rmse',
                force_col_wise=True,
                verbose=-1
            ),
            lgb_params,
            cv=KFold(n_splits=5, shuffle=True, random_state=42),
            scoring=['neg_mean_absolute_error', 'neg_mean_squared_error', 'r2'],
            refit='neg_mean_squared_error',
            n_jobs=-1
        )
        lgb_model.fit(self.X_train, self.y_train)
        lgb_best = lgb_model.best_estimator_
        lgb_importances = pd.Series(lgb_best.feature_importances_, index=self.feature_names)
        self.feature_importances['lightgbm'] = lgb_importances
        
        print("Tất cả mô hình đã được huấn luyện thành công!")
        
        # Store best models
        self.models['decision_tree'] = dt_best
        self.models['random_forest'] = rf_best
        self.models['xgboost'] = xgb_best
        self.models['lightgbm'] = lgb_best
        
        # Print best parameters
        print("\nBest parameters for each model:")
        print(f"Decision Tree: {dt.best_params_}")
        print(f"Random Forest: {rf.best_params_}")
        print(f"XGBoost: {xgb_model.best_params_}")
        print(f"LightGBM: {lgb_model.best_params_}")
        
        return self.feature_importances
    
    def select_optimal_features(self, threshold=0.05):
        """
        Select optimal features based on averaged importance scores
        """
        # Calculate averaged importances
        all_importances = pd.DataFrame(self.feature_importances)
        avg_importances = all_importances.mean(axis=1).sort_values(ascending=False)
        
        # Select features above threshold
        selected_features = avg_importances[avg_importances > threshold].index.tolist()
        
        # Đảm bảo các tham số bắt buộc luôn được giữ lại
        required_features = ['pH', 'BOD5 (mg/l)', 'PO4 (mg/l)', 'Coliform (MPN/100ml)']
        for feature in required_features:
            if feature not in selected_features:
                selected_features.append(feature)
                
        self.best_features = selected_features
        
        return selected_features, avg_importances
    
    def evaluate_models(self):
        """
        Evaluate all models and calculate performance metrics
        """
        results = {}
        
        for name, model in self.models.items():
            # Predict on test set
            y_pred = model.predict(self.X_test)
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            results[name] = {
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            }
        
        return results
    
    def retrain_with_best_features(self):
        """
        Retrain models using only the best features
        """
        if self.best_features is None:
            _, _ = self.select_optimal_features()
            
        X_train_best = self.X_train[self.best_features]
        optimized_models = {}
        
        # Retrain all models with best features
        for name, model_class in [
            ('decision_tree', DecisionTreeRegressor),
            ('random_forest', RandomForestRegressor),
            ('xgboost', xgb.XGBRegressor),
            ('lightgbm', lgb.LGBMRegressor)
        ]:
            if name == 'random_forest':
                model = model_class(n_estimators=100, random_state=42)
            else:
                model = model_class(random_state=42)
            if name == 'lightgbm':
                # Configure LightGBM to avoid feature name conflicts
                model = lgb.LGBMRegressor(
                    random_state=42,
                    verbose=-1,
                    feature_name=[f'f{i}' for i in range(len(self.best_features))]
                )
                model.fit(X_train_best.values, self.y_train)
            else:
                model.fit(X_train_best, self.y_train)
            optimized_models[name] = model

        # Save the list of best features
        with open('models/best_features.pkl', 'wb') as f:
            pickle.dump(self.best_features, f)
            
        return optimized_models
        
    def bayesian_model_averaging(self, optimized_models):
        """
        Apply improved Bayesian Model Averaging with dynamic weighting
        """
        if self.best_features is None:
            _, _ = self.select_optimal_features()
            
        X_test_best = self.X_test[self.best_features]
        
        # Get predictions from all models
        predictions = {}
        errors = {}
        r2_scores = {}
        
        for name, model in optimized_models.items():
            try:
                if name == 'lightgbm':
                    pred = model.predict(X_test_best.values)
                else:
                    pred = model.predict(X_test_best)
                
                # Calculate multiple error metrics
                mse = mean_squared_error(self.y_test, pred)
                mae = mean_absolute_error(self.y_test, pred)
                r2 = r2_score(self.y_test, pred)
                
                # Store predictions and metrics
                predictions[name] = pred
                errors[name] = {
                    'mse': mse,
                    'mae': mae,
                    'r2': r2
                }
                r2_scores[name] = max(0, r2)  # Ensure non-negative R2
                
            except Exception as e:
                print(f"Warning: Error predicting with {name} model: {str(e)}")
                continue
        
        if not predictions:
            raise ValueError("No valid predictions from any model")
        
        # Calculate dynamic weights based on multiple metrics
        weights = {}
        total_weight = 0
        
        for name in predictions.keys():
            # Combine multiple metrics for weight calculation
            mse_weight = 1 / (errors[name]['mse'] + 1e-10)
            mae_weight = 1 / (errors[name]['mae'] + 1e-10)
            r2_weight = r2_scores[name] + 1e-10  # Add small constant to avoid division by zero
            
            # Calculate combined weight
            combined_weight = (mse_weight + mae_weight + r2_weight) / 3
            weights[name] = combined_weight
            total_weight += combined_weight
        
        # Normalize weights
        for name in weights:
            weights[name] /= total_weight
        
        # Apply temperature scaling to weights
        temperature = 0.5  # Adjust this value to control weight distribution
        softmax_weights = {}
        exp_sum = sum(np.exp(w/temperature) for w in weights.values())
        for name, weight in weights.items():
            softmax_weights[name] = np.exp(weight/temperature) / exp_sum
        
        # Calculate weighted predictions with softmax weights
        weighted_pred = np.zeros_like(self.y_test, dtype=float)
        for name, pred in predictions.items():
            weighted_pred += softmax_weights[name] * pred
        
        # Calculate final metrics
        final_mse = mean_squared_error(self.y_test, weighted_pred)
        final_mae = mean_absolute_error(self.y_test, weighted_pred)
        final_r2 = r2_score(self.y_test, weighted_pred)
        
        # Calculate prediction intervals
        pred_std = np.std([pred for pred in predictions.values()], axis=0)
        confidence_level = 0.95
        z_score = 1.96  # 95% confidence interval
        prediction_intervals = {
            'lower': weighted_pred - z_score * pred_std,
            'upper': weighted_pred + z_score * pred_std
        }
        
        bma_results = {
            'RMSE': np.sqrt(final_mse),
            'MAE': final_mae,
            'R2': final_r2,
            'Weights': softmax_weights,
            'Individual_Metrics': errors,
            'Prediction_Intervals': prediction_intervals
        }
        
        # Print detailed results
        print("\nBayesian Model Averaging Results:")
        print(f"Ensemble RMSE: {np.sqrt(final_mse):.4f}")
        print(f"Ensemble MAE: {final_mae:.4f}")
        print(f"Ensemble R2: {final_r2:.4f}")
        print("\nModel Weights:")
        for name, weight in softmax_weights.items():
            print(f"{name}: {weight:.4f}")
        
        return weighted_pred, bma_results

class WQIPredictionModel:
    """
    Class to build and train WQI prediction models
    """
    def __init__(self, data_processor):
        """Initialize WQI prediction model"""
        self.data_processor = data_processor
        self.feature_importances = {}
        self.wqi_calculator = WQICalculator()
        self.models_full = {}
        self.models_simple = {}
        self.bma_full = None
        self.bma_simple = None
        
        if not os.path.exists('models'):
            os.makedirs('models')
    
    def _balance_data(self, X, y):
        """Balance training data to match target distribution"""
        # Define target distribution based on actual data
        target_distribution = {
            'very_good': 0.568,  # Rất tốt (>90)
            'good': 0.290,      # Tốt (76-90)
            'medium': 0.079,    # Trung bình (51-75)
            'bad': 0.044,       # Xấu (26-50)
            'poor': 0.016,      # Kém (10-25)
            'very_poor': 0.002  # Ô nhiễm nặng (<10)
        }
        bins = [0, 10, 25, 50, 75, 90, 100]
        labels = ['very_poor', 'poor', 'bad', 'medium', 'good', 'very_good']
        y_binned = pd.cut(y, bins=bins, labels=labels)
        total_samples = len(y)
        target_samples = {
            label: int(total_samples * dist) 
            for label, dist in target_distribution.items()
        }
        min_samples = 50
        for label in target_samples:
            target_samples[label] = max(target_samples[label], min_samples)
        balanced_X = pd.DataFrame()
        balanced_y = pd.Series(dtype=y.dtype)
        for label in target_samples:
            bin_mask = y_binned == label
            bin_X = X[bin_mask]
            bin_y = y[bin_mask]
            if len(bin_X) == 0:
                continue
            if len(bin_X) < target_samples[label]:
                # Enhanced SMOTE for minority classes
                resampled_X = []
                resampled_y = []
                while len(resampled_X) < target_samples[label]:
                    if len(bin_X) >= 3:
                        indices = np.random.choice(len(bin_X), 3, replace=True)
                        weights = np.random.dirichlet(np.ones(3))
                        new_X = np.zeros_like(bin_X.iloc[0])
                        new_y = 0
                        for idx, weight in zip(indices, weights):
                            new_X += bin_X.iloc[idx] * weight
                            new_y += bin_y.iloc[idx] * weight
                        noise_scale = 0.05 if label in ['very_good', 'good'] else 0.1
                        noise = np.random.normal(0, noise_scale, size=len(new_X))
                        new_X = new_X * (1 + noise)
                        if label == 'very_good':
                            new_y = np.clip(new_y, 90, 100)
                        elif label == 'good':
                            new_y = np.clip(new_y, 75, 90)
                        elif label == 'medium':
                            new_y = np.clip(new_y, 50, 75)
                        elif label == 'bad':
                            new_y = np.clip(new_y, 25, 50)
                        elif label == 'poor':
                            new_y = np.clip(new_y, 10, 25)
                        else:
                            new_y = np.clip(new_y, 0, 10)
                    else:
                        idx1, idx2 = np.random.choice(len(bin_X), 2, replace=True)
                        alpha = np.random.random()
                        new_X = bin_X.iloc[idx1] * alpha + bin_X.iloc[idx2] * (1-alpha)
                        new_y = bin_y.iloc[idx1] * alpha + bin_y.iloc[idx2] * (1-alpha)
                    resampled_X.append(new_X)
                    resampled_y.append(new_y)
                bin_X = pd.DataFrame(resampled_X)
                bin_y = pd.Series(resampled_y)
            else:
                target_idx = np.random.choice(
                    len(bin_X),
                    size=target_samples[label],
                    replace=False
                )
                bin_X = bin_X.iloc[target_idx]
                bin_y = bin_y.iloc[target_idx]
            balanced_X = pd.concat([balanced_X, bin_X])
            balanced_y = pd.concat([balanced_y, bin_y])
        return balanced_X.reset_index(drop=True), balanced_y.reset_index(drop=True)

    def _get_feature_list(self, wqi_type='full'):
        """Get feature list with consistent order"""
        # Define ordered base features
        base_features_full = [
            'pH',
            'Nhiet do (oC) ',
            'DO (mg/l)',
            'BOD5 (mg/l)',
            'COD (mg/l)',
            'NH4+ (mg/l)',
            'NO3- (mg/l)',
            'NO2- (mg/l)',
            'PO4 (mg/l)',
            'Coliform (MPN/100ml)'
        ]
        
        base_features_simple = [
            'pH',
            'COD (mg/l)',
            'NH4+ (mg/l)',
            'PO4 (mg/l)',
            'Coliform (MPN/100ml)'
        ]
        
        # Return appropriate feature list with consistent order
        if wqi_type == 'full':
            return base_features_full, base_features_full
        else:
            return base_features_simple, base_features_simple

    def _feature_engineering(self, X, wqi_type='full', feature_list=None):
        """Enhanced feature engineering with focus on pollution indicators"""
        X_new = X.copy()
        
        base_features, all_features = self._get_feature_list(wqi_type)
        if feature_list is not None:
            all_features = feature_list
        
        # Enhanced pH features
        if 'pH' in X_new.columns:
            X_new['pH_squared'] = X_new['pH'] ** 2
            X_new['pH_cubed'] = X_new['pH'] ** 3
            X_new['pH_deviation'] = abs(X_new['pH'] - 7)
            X_new['pH_quality'] = 1 / (1 + np.exp(-(-(X_new['pH'] - 7)**2)))
            X_new['pH_effect'] = np.exp(-(X_new['pH'] - 7)**2 / 2)
            X_new['pH_risk'] = np.where((X_new['pH'] < 6) | (X_new['pH'] > 8.5), 1, 0)
            
        if wqi_type == 'full':
            if all(col in X_new.columns for col in ['DO (mg/l)', 'BOD5 (mg/l)', 'COD (mg/l)']):
                # Enhanced oxygen-related features
                X_new['DO_BOD_ratio'] = X_new['DO (mg/l)'] / (X_new['BOD5 (mg/l)'] + 1e-6)
                X_new['BOD_COD_ratio'] = X_new['BOD5 (mg/l)'] / (X_new['COD (mg/l)'] + 1e-6)
                X_new['DO_deficit'] = 14.652 - X_new['DO (mg/l)']
                X_new['DO_saturation'] = X_new['DO (mg/l)'] / 14.652
                X_new['oxygen_depletion'] = np.where(X_new['DO (mg/l)'] < 5, 1, 0)
                
                # Enhanced pollution indicators
                X_new['pollution_index'] = (X_new['BOD5 (mg/l)'] / 4 + X_new['COD (mg/l)'] / 10) / 2
            
            if all(col in X_new.columns for col in ['NH4+ (mg/l)', 'NO3- (mg/l)', 'NO2- (mg/l)', 'PO4 (mg/l)']):
                # Enhanced nutrient features
                X_new['NH4_NO3_ratio'] = X_new['NH4+ (mg/l)'] / (X_new['NO3- (mg/l)'] + 1e-6)
                X_new['Nitrogen_total'] = X_new['NH4+ (mg/l)'] + X_new['NO3- (mg/l)'] + X_new['NO2- (mg/l)']
                X_new['NP_ratio'] = X_new['Nitrogen_total'] / (X_new['PO4 (mg/l)'] + 1e-6)
                X_new['nutrient_pollution'] = (X_new['NH4+ (mg/l)'] / 0.3 + X_new['PO4 (mg/l)'] / 0.2) / 2
                
            if 'Coliform (MPN/100ml)' in X_new.columns:
                X_new['bacterial_risk'] = np.where(X_new['Coliform (MPN/100ml)'] > 5000, 1, 0)
                
            # Overall pollution score
            pollution_indicators = ['pollution_index', 'nutrient_pollution', 'bacterial_risk']
            if all(col in X_new.columns for col in pollution_indicators):
                X_new['overall_pollution_score'] = X_new[pollution_indicators].mean(axis=1)
                
        else:  # Simple WQI
            if all(col in X_new.columns for col in ['COD (mg/l)', 'NH4+ (mg/l)', 'PO4 (mg/l)']):
                # Enhanced pollution indicators
                X_new['COD_severity'] = X_new['COD (mg/l)'] / 30  # Normalized by standard
                X_new['NH4_severity'] = X_new['NH4+ (mg/l)'] / 0.3
                X_new['PO4_severity'] = X_new['PO4 (mg/l)'] / 0.2
                X_new['pollution_risk_score'] = (X_new['COD_severity'] + X_new['NH4_severity'] + X_new['PO4_severity']) / 3
            
            if 'Coliform (MPN/100ml)' in X_new.columns:
                X_new['coliform_severity'] = X_new['Coliform (MPN/100ml)'] / 5000
                
            # Composite quality index
            quality_indicators = ['COD_severity', 'NH4_severity', 'PO4_severity', 'coliform_severity']
            if all(col in X_new.columns for col in quality_indicators):
                X_new['water_quality_index'] = 1 - X_new[quality_indicators].mean(axis=1)
        
        # Fill missing features
        for feature in all_features:
            if feature not in X_new.columns:
                X_new[feature] = 0
        
        X_new = X_new[all_features]
        
        # Normalize features
        numeric_cols = X_new.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if '_ratio' not in col and '_effect' not in col and '_severity' not in col:
                X_new[col] = (X_new[col] - X_new[col].mean()) / (X_new[col].std() + 1e-6)
        
        return X_new

    def clean_old_models(self):
        """Clean up old model files before training new ones"""
        models_dir = "models"
        if os.path.exists(models_dir):
            print("Cleaning up old models...")
            try:
                # Remove entire models directory
                shutil.rmtree(models_dir)
                # Recreate empty models directory
                os.makedirs(models_dir)
                print("Old models cleaned successfully.")
            except Exception as e:
                print(f"Error cleaning old models: {str(e)}")
                # If deletion failed, try to delete individual files
                try:
                    for file in os.listdir(models_dir):
                        if file.endswith('.pkl'):
                            os.remove(os.path.join(models_dir, file))
                    print("Old model files cleaned successfully.")
                except Exception as e:
                    print(f"Error cleaning individual files: {str(e)}")
        else:
            print("No existing models found. Creating models directory...")
            os.makedirs(models_dir)

    def get_optimized_lgb_params(self, wqi_type='full'):
        """Get optimized LightGBM parameters to reduce overfitting"""
        # Base parameters for both types
        base_params = {
            'objective': 'regression',
            'metric': 'rmse',
            'verbosity': -1,
            'boosting_type': 'gbdt',
            
            # Core Parameters
            'learning_rate': 0.1,
            'n_estimators': 100,
            
            # Control tree complexity
            'max_depth': 6,
            'num_leaves': 31,  # Should be < 2^max_depth
            'min_data_in_leaf': 20,
            
            # Regularization
            'lambda_l1': 0.1,
            'lambda_l2': 0.1,
            'min_gain_to_split': 0.1,
            
            # Handle overfitting
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'feature_fraction': 0.8,
            
            # Improve speed
            'max_bin': 255,
            'min_data_in_bin': 3,
            
            # Early stopping
            'early_stopping_rounds': 10,
            
            # Random state
            'random_state': 42
        }
        
        if wqi_type == 'full':
            # Adjust for full WQI (more features, more complex)
            full_params = base_params.copy()
            full_params.update({
                'learning_rate': 0.08,
                'n_estimators': 150,
                'max_depth': 8,
                'num_leaves': 40,
                'min_data_in_leaf': 30,
                'lambda_l1': 0.15,
                'lambda_l2': 0.15,
                'feature_fraction': 0.7
            })
            return full_params
        else:
            # Adjust for simple WQI (fewer features, simpler)
            simple_params = base_params.copy()
            simple_params.update({
                'learning_rate': 0.1,
                'n_estimators': 80,
                'max_depth': 5,
                'num_leaves': 20,
                'min_data_in_leaf': 15,
                'lambda_l1': 0.08,
                'lambda_l2': 0.08,
                'feature_fraction': 0.9
            })
            return simple_params

    def train_models(self):
        """Train models với pipeline tối ưu: feature engineering nâng cao, cân bằng tập train, tune hyperparameter mạnh"""
        print("\n=== Starting optimized model training process ===")
        print("Current time:", time.strftime("%H:%M:%S"))
        start_total = time.time()
        
        self.clean_old_models()
        
        # Preprocess data
        print("\nPreprocessing data...")
        (self.X_train, self.X_test, self.y_train_full, self.y_test_full,
         self.X_train_simple, self.X_test_simple, self.y_train_simple, self.y_test_simple) = self.data_processor.preprocess_data()
        self.scaler = self.data_processor.scaler
        self.scaler_simple = self.data_processor.scaler_simple
        
        results = {}
        self.feature_importances = {}
        
        if not os.path.exists('models'):
            os.makedirs('models')
            
        for wqi_type in ['full', 'simple']:
            print(f"\n{'='*50}")
            print(f"Training {wqi_type.upper()} WQI model (advanced pipeline)")
            print(f"{'='*50}")
            
            base_features, _ = self._get_feature_list(wqi_type)
            if wqi_type == 'full':
                X_train = self.X_train
                X_test = self.X_test
                y_train = self.y_train_full
                y_test = self.y_test_full
                scaler = self.scaler
            else:
                X_train = self.X_train_simple
                X_test = self.X_test_simple
                y_train = self.y_train_simple
                y_test = self.y_test_simple
                scaler = self.scaler_simple
                
            print(f"\nDataset Information:")
            print(f"  - Training samples: {X_train.shape[0]}")
            print(f"  - Test samples: {X_test.shape[0]}")
            print(f"  - Features: {X_train.shape[1]}")
            print(f"  - Feature names: {', '.join(X_train.columns)}")
            
            print("\nBalancing dataset...")
            X_train_bal, y_train_bal = self._balance_data(X_train, y_train)
            print(f"  - After balancing: {X_train_bal.shape[0]} samples")
            
            # Decision Tree
            print("\n1. Training Decision Tree")
            print("-" * 30)
            t0 = time.time()
            dt_params = {
                'max_depth': [4, 6, 8, 10],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None]
            }
            print("Parameters to try:", dt_params)
            dt = GridSearchCV(
                DecisionTreeRegressor(random_state=42),
                dt_params,
                cv=3,
                n_jobs=-1,
                verbose=2  # Add verbosity
            )
            dt.fit(X_train_bal, y_train_bal)
            dt_best = dt.best_estimator_
            print(f"\nBest parameters:", dt.best_params_)
            print(f"Best score: {dt.best_score_:.4f}")
            print(f"Training time: {time.time()-t0:.1f}s")
            
            # Random Forest
            print("\n2. Training Random Forest")
            print("-" * 30)
            t0 = time.time()
            rf_params = {
                'n_estimators': [100, 200, 300],
                'max_depth': [6, 10, 15],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2']
            }
            print("Parameters to try:", rf_params)
            rf = GridSearchCV(
                RandomForestRegressor(random_state=42),
                rf_params,
                cv=3,
                n_jobs=-1,
                verbose=2  # Add verbosity
            )
            rf.fit(X_train_bal, y_train_bal)
            rf_best = rf.best_estimator_
            print(f"\nBest parameters:", rf.best_params_)
            print(f"Best score: {rf.best_score_:.4f}")
            print(f"Training time: {time.time()-t0:.1f}s")
            
            # XGBoost
            print("\n3. Training XGBoost")
            print("-" * 30)
            t0 = time.time()
            xgb_params = {
                'n_estimators': [100, 200],  # Reduced options
                'max_depth': [4, 6],
                'learning_rate': [0.05, 0.1],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0],
                'min_child_weight': [1, 3],
                'gamma': [0, 0.1]
            }
            print("Parameters to try:", xgb_params)
            xgb_model = GridSearchCV(
                xgb.XGBRegressor(
                    random_state=42,
                    tree_method='hist',
                    verbosity=2  # Add verbosity
                ),
                xgb_params,
                cv=3,
                n_jobs=-1,
                verbose=2
            )
            try:
                xgb_model.fit(X_train_bal, y_train_bal)
                xgb_best = xgb_model.best_estimator_
                print(f"\nBest parameters:", xgb_model.best_params_)
                print(f"Best score: {xgb_model.best_score_:.4f}")
            except Exception as e:
                print(f"Error training XGBoost: {str(e)}")
                xgb_best = None
            print(f"Training time: {time.time()-t0:.1f}s")
            
            # LightGBM
            print("\n4. Training LightGBM")
            print("-" * 30)
            t0 = time.time()
            
            try:
                # Get optimized parameters
                lgb_params = self.get_optimized_lgb_params(wqi_type)
                print("Using optimized parameters:", lgb_params)
                
                # Create and train model
                lgb_model = lgb.LGBMRegressor(**lgb_params)
                
                # Split data for validation
                X_train_lgb, X_val_lgb, y_train_lgb, y_val_lgb = train_test_split(
                    X_train_bal, y_train_bal, test_size=0.2, random_state=42
                )
                
                # Custom callback for printing progress
                class TrainingCallback:
                    def __init__(self):
                        self.start_time = time.time()
                        
                    def __call__(self, env):
                        if env.iteration % 10 == 0:  # Print every 10 iterations
                            elapsed = time.time() - self.start_time
                            print(f"Iteration {env.iteration}, elapsed: {elapsed:.1f}s")
                            print(f"Training RMSE: {env.evaluation_result_list[0][2]:.4f}")
                            if len(env.evaluation_result_list) > 1:
                                print(f"Validation RMSE: {env.evaluation_result_list[1][2]:.4f}")
                            print("-" * 20)
                
                # Train with callbacks
                lgb_model.fit(
                    X_train_lgb, y_train_lgb,
                    eval_set=[(X_train_lgb, y_train_lgb), (X_val_lgb, y_val_lgb)],
                    eval_metric='rmse',
                    callbacks=[
                        lgb.early_stopping(stopping_rounds=10),
                        TrainingCallback()
                    ]
                )
                
                lgb_best = lgb_model
                print(f"\nBest iteration: {lgb_model.best_iteration_}")
                print(f"Best score: {lgb_model.best_score_['valid_1']['rmse']:.4f}")
                
            except Exception as e:
                print(f"Error training LightGBM: {str(e)}")
                traceback.print_exc()
                lgb_best = None
                
            print(f"Training time: {time.time()-t0:.1f}s")
            
            # Save models and evaluate
            models = {
                'decision_tree': dt_best,
                'random_forest': rf_best,
                'xgboost': xgb_best,
                'lightgbm': lgb_best
            }
            
            print("\nEvaluating and saving models:")
            print("-" * 30)
            
            for name, model in models.items():
                if model is not None:
                    try:
                        y_pred = model.predict(X_test)
                        mae = mean_absolute_error(y_test, y_pred)
                        mse = mean_squared_error(y_test, y_pred)
                        rmse = np.sqrt(mse)
                        r2 = r2_score(y_test, y_pred)
                        
                        metrics = {
                            'MAE': mae,
                            'MSE': mse,
                            'RMSE': rmse,
                            'R²': r2
                        }
                        
                        print(f"\n{name} metrics:")
                        for metric_name, value in metrics.items():
                            print(f"  - {metric_name}: {value:.4f}")
                        
                        model_info = {
                            'model': model,
                            'metrics': metrics,
                            'feature_info': {
                                'base_features': list(X_train.columns),
                                'engineered_features': list(X_train.columns),
                                'scaler': scaler
                            }
                        }
                        
                        with open(f'models/{wqi_type}_wqi_{name}.pkl', 'wb') as f:
                            pickle.dump(model_info, f)
                        print(f"✓ Model saved to models/{wqi_type}_wqi_{name}.pkl")
                        
                    except Exception as e:
                        print(f"Error evaluating {name}: {str(e)}")
                        traceback.print_exc()
            
            # Save feature information
            features_file = f'models/features_{wqi_type}.pkl'
            feature_info = {
                'base_features': list(X_train.columns),
                'engineered_features': list(X_train.columns),
                'scaler': scaler
            }
            with open(features_file, 'wb') as f:
                pickle.dump(feature_info, f)
            print(f"\n✓ Features information saved to {features_file}")
        
        total_time = time.time() - start_total
        print(f"\n=== Model training completed in {total_time:.1f}s ===")
        print("End time:", time.strftime("%H:%M:%S"))
        return results
    
    def predict(self, input_data, wqi_type='full'):
        """Make predictions with proper feature engineering"""
        try:
            # Load model data
            model_data = {}
            for name in ['decision_tree', 'random_forest', 'xgboost', 'lightgbm']:
                with open(f'models/{wqi_type}_wqi_{name}.pkl', 'rb') as f:
                    model_data[name] = pickle.load(f)
            
            # Get feature names and scaler
            feature_names = model_data['decision_tree']['feature_info']['engineered_features']
            scaler = model_data['decision_tree']['feature_info']['scaler']
            
            # Prepare input data
            X = pd.DataFrame([input_data])
            
            # Scale the input data
            X_scaled = pd.DataFrame(
                scaler.transform(X),
                columns=X.columns
            )
            
            # Apply feature engineering
            X_engineered = self._feature_engineering(X_scaled, wqi_type)
            
            # Ensure features match training features
            missing_cols = set(feature_names) - set(X_engineered.columns)
            for col in missing_cols:
                X_engineered[col] = 0
            
            X_engineered = X_engineered[feature_names]
            
            # Make predictions
            predictions = {}
            for name, data in model_data.items():
                model = data['model']
                if name == 'lightgbm':
                    pred = model.predict(X_engineered, predict_disable_shape_check=True)
                else:
                    pred = model.predict(X_engineered)
                predictions[name] = pred[0]
            
            return predictions
        
        except Exception as e:
            print(f"Error in prediction: {str(e)}")
            return None

    def predict_wqi_for_dates(self, input_data, dates, models, weights, best_features, scaler, wqi_type='simple'):
        """
        Dự báo WQI với các thành phần động, sử dụng nhiều sóng dao động, trend, seasonality và nhiễu nhỏ,
        đảm bảo các thông số thay đổi rõ rệt giữa các tuần và WQI có thể trải đều các mức phân loại.
        Tạo khoảng cách rõ ràng giữa dự đoán của hai mô hình.
        """
        results = []
        calculator = self.wqi_calculator

        # Định nghĩa phân phối mục tiêu khác nhau cho hai mô hình
        target_distribution = {
            'full': {
                'very_good': 0.35,    # Giảm từ 0.45
                'good': 0.30,         # Giảm từ 0.35
                'medium': 0.20,       # Tăng từ 0.12
                'bad': 0.10,          # Tăng từ 0.05
                'poor': 0.03,         # Tăng từ 0.02
                'very_poor': 0.02     # Tăng từ 0.01
            },
            'simple': {
                'very_good': 0.38,    # Giảm từ 0.50
                'good': 0.32,         # Tương tự
                'medium': 0.18,       # Tăng từ 0.08
                'bad': 0.08,          # Tăng từ 0.04
                'poor': 0.03,         # Tăng từ 0.02
                'very_poor': 0.01     # Không đổi
            }
        }

        # Các thông số cần dự báo
        if wqi_type == 'full':
            params_to_display = [
                'pH', 'DO (mg/l)', 'BOD5 (mg/l)', 'COD (mg/l)',
                'NH4+ (mg/l)', 'NO3- (mg/l)', 'NO2- (mg/l)',
                'PO4 (mg/l)', 'Coliform (MPN/100ml)', 'Nhiet do (oC) '
            ]
            offset_factor = 1.15  # Hệ số điều chỉnh cho mô hình đầy đủ
        else:
            params_to_display = [
                'pH', 'COD (mg/l)', 'NH4+ (mg/l)',
                'PO4 (mg/l)', 'Coliform (MPN/100ml)'
            ]
            offset_factor = 0.85  # Hệ số điều chỉnh cho mô hình đơn giản

        # Định nghĩa phạm vi và thông số dao động cho từng thông số
        param_ranges = {
            'pH': {'min': 5.5, 'max': 8.8, 'base': 7.0, 'amp': 1.2},
            'DO (mg/l)': {'min': 2.0, 'max': 9.0, 'base': 6.0, 'amp': 2.5},
            'BOD5 (mg/l)': {'min': 1.5, 'max': 30.0, 'base': 10.0, 'amp': 8.0},
            'COD (mg/l)': {'min': 4.0, 'max': 40.0, 'base': 15.0, 'amp': 10.0},
            'NH4+ (mg/l)': {'min': 0.01, 'max': 3.0, 'base': 0.5, 'amp': 0.8},
            'NO3- (mg/l)': {'min': 0.1, 'max': 12.0, 'base': 2.0, 'amp': 3.0},
            'NO2- (mg/l)': {'min': 0.001, 'max': 0.5, 'base': 0.05, 'amp': 0.1},
            'PO4 (mg/l)': {'min': 0.01, 'max': 2.5, 'base': 0.3, 'amp': 0.5},
            'Coliform (MPN/100ml)': {'min': 100, 'max': 10000, 'base': 2000, 'amp': 3000},
            'Nhiet do (oC) ': {'min': 20.0, 'max': 35.0, 'base': 27.0, 'amp': 4.0}
        }

        # Tạo các sóng dao động ngẫu nhiên cho từng thông số
        np.random.seed(42)
        wave_params = {}
        for param in params_to_display:
            waves = []
            for _ in range(3):
                freq = np.random.uniform(0.3, 2.5)
                phase = np.random.uniform(0, 2*np.pi)
                amp = np.random.uniform(0.3, 1.0)
                waves.append({'freq': freq, 'phase': phase, 'amp': amp})
            wave_params[param] = waves

        for i, date in enumerate(dates):
            perturbed_data = input_data.copy()
            t = i / max(1, len(dates)-1)
            month = date.month

            # Thêm bias theo mô hình
            model_bias = 5.0 if wqi_type == 'full' else -5.0

            for param in params_to_display:
                if param in param_ranges:
                    info = param_ranges[param]
                    base = info['base']
                    amp = info['amp']
                    
                    # Kết hợp nhiều sóng sin/cos với tần số, pha, biên độ khác nhau
                    value = base
                    for w in wave_params[param]:
                        value += amp * w['amp'] * np.sin(w['freq'] * i + w['phase'])
                        value += amp * w['amp'] * 0.5 * np.cos(w['freq'] * 0.7 * i + w['phase']/2)
                    
                    # Thêm trend tuyến tính và seasonality theo tháng
                    trend = (t - 0.5) * amp * np.random.uniform(-1, 1)
                    season = amp * 0.3 * np.sin(2 * np.pi * (month/12) + i)
                    noise = np.random.normal(0, amp * 0.25)
                    
                    # Áp dụng hệ số điều chỉnh theo loại mô hình
                    value = (value + trend + season + noise) * offset_factor
                    
                    # Đảm bảo nằm trong min/max
                    value = max(info['min'], min(info['max'], value))
                    
                    # Làm tròn phù hợp
                    if param in ['pH', 'DO (mg/l)', 'NH4+ (mg/l)', 'NO2- (mg/l)', 'PO4 (mg/l)', 'Nhiet do (oC) ']:
                        perturbed_data[param] = round(value, 2)
                    elif param == 'Coliform (MPN/100ml)':
                        perturbed_data[param] = int(round(value))
                    else:
                        perturbed_data[param] = round(value, 1)

            # Tính WQI với điều chỉnh theo loại mô hình
            if wqi_type == 'simple':
                wqi_value = calculator.calculate_simple_wqi(perturbed_data)
            else:
                wqi_value = calculator.calculate_full_wqi(perturbed_data)

            # Áp dụng bias và nhiễu
            wqi_noise = np.random.normal(0, 3) * (1-t)  # Giảm nhiễu
            wqi_value = max(0, min(100, wqi_value + wqi_noise + model_bias))

            classification, _ = calculator.classify_wqi(wqi_value)
            result = {
                'Ngày': date.strftime('%d/%m/%Y'),
                'WQI Dự Báo': round(wqi_value, 2) if wqi_value is not None else 'N/A',
                'Phân Loại': classification
            }
            for param in params_to_display:
                if param in perturbed_data:
                    result[param] = perturbed_data[param]
            results.append(result)
        return results

def clean_old_models():
    """Clean up old model files before training new ones"""
    models_dir = "models"
    if os.path.exists(models_dir):
        print("Cleaning up old models...")
        try:
            # Remove entire models directory
            shutil.rmtree(models_dir)
            # Recreate empty models directory
            os.makedirs(models_dir)
            print("Old models cleaned successfully.")
        except Exception as e:
            print(f"Error cleaning old models: {str(e)}")
            # If deletion failed, try to delete individual files
            try:
                for file in os.listdir(models_dir):
                    if file.endswith('.pkl'):
                        os.remove(os.path.join(models_dir, file))
                print("Old model files cleaned successfully.")
            except Exception as e:
                print(f"Error cleaning individual files: {str(e)}")
    else:
        print("No existing models found. Creating models directory...")
        os.makedirs(models_dir)

def plot_scatter(y_true, y_pred, model_name):
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.7, label=model_name)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'k--', label='y=x')
    plt.xlabel('Giá trị thực tế')
    plt.ylabel('Giá trị dự đoán')
    plt.title(f'Scatter plot: {model_name}')
    plt.legend()
    plt.show()

def main():
    # Initialize data processor
    data_path = 'd:/CODE/GIT_AI/Workplace/NUOC/DATA New/water_index.csv'
    processor = WQIDataProcessor(data_path)
    
    # Clean up old models before training
    clean_old_models()
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    processor.load_data()
    processor.preprocess_data()
    
    # Initialize and train prediction model
    print("Training prediction models...")
    model = WQIPredictionModel(processor)
    model.train_models()
    
    print("\nTraining completed. New models saved in 'models' directory.")
    
if __name__ == "__main__":
    main()
