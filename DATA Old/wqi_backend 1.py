import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
import pickle
import os
import warnings
import random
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

    def calculate_wqi_CL(self, cl):
        # Threshold values based on QD 1460/TCMT
        if cl <= 300:
            return 100
        elif cl < 350:
            return (350 - cl) * 100 / 50
        elif cl < 400:
            return (400 - cl) * 50 / 50
        else:
            return 0
    
    def calculate_full_wqi(self, row):
        """Calculate WQI with 10 parameters using the new Excel formula.
        Formula structure: (WQI_pH/100) * POWER((Avg_GroupIV)^2 * WQI_Coliform, 1/3)
        where Avg_GroupIV now includes DO as one of its 7 components
        """
        required_params = [
            'pH',               # D2 - Nhóm 1
            'Nhiet do (oC) ',   # C2 - Cho WQI_DO
            'DO (mg/l)',        # G2 - Nhóm 4 (không còn là nhân tố riêng)
            'BOD5 (mg/l)',      # I2 - Nhóm 4
            'COD (mg/l)',       # J2 - Nhóm 4
            'NH4+ (mg/l)',      # L2 - Nhóm 4
            'NO3- (mg/l)',      # M2 - Nhóm 4
            'NO2- (mg/l)',      # N2 - Nhóm 4
            'PO4 (mg/l)',       # O2 - Nhóm 4
            'Coliform (MPN/100ml)' # Q2 - Nhóm 5
        ]

        if any(param not in row or pd.isna(row[param]) for param in required_params):
            return None

        try:
            # Calculate individual WQI components
            
            # 1. WQI_pH
            pH_val = row['pH']
            if pH_val < 5.5:
                wqi_ph = 10
            elif pH_val < 6:
                wqi_ph = ((pH_val - 5.5)/(6 - 5.5)) * (100 - 10) + 10
            elif pH_val <= 8.5:
                wqi_ph = 100
            elif pH_val < 9:
                wqi_ph = 100 - ((pH_val - 8.5)/(9 - 8.5)) * (100 - 10)
            else:
                wqi_ph = 10

            # 2. Calculate DO percentage saturation based on temperature
            temp_val = row['Nhiet do (oC) ']
            do_obs_val = row['DO (mg/l)']
            do_bh = 14.652 - (0.41022 * temp_val) + (0.00799107 * (temp_val**2)) - (0.000077774 * (temp_val**3))
            
            if do_bh > 0:
                do_phantram = (do_obs_val / do_bh) * 100
                if do_phantram <= 20:
                    wqi_do = 0
                elif do_phantram < 88:
                    wqi_do = (do_phantram - 20) * 100 / 68
                elif do_phantram <= 112:
                    wqi_do = 100
                elif do_phantram < 200:
                    wqi_do = 100 - (do_phantram - 112) * 100 / 88
                else:
                    wqi_do = 0
            else:
                wqi_do = 10

            # 3. WQI_BOD
            bod_val = row['BOD5 (mg/l)']
            if bod_val <= 4:
                wqi_bod = 100
            elif bod_val < 6:
                wqi_bod = 100 - ((bod_val - 4) / (6 - 4)) * (100 - 75)
            elif bod_val < 15:
                wqi_bod = 75 - ((bod_val - 6) / (15 - 6)) * (75 - 50)
            elif bod_val < 25:
                wqi_bod = 50 - ((bod_val - 15) / (25 - 15)) * (50 - 25)
            else:
                wqi_bod = 0

            # 4. WQI_COD
            cod_val = row['COD (mg/l)']
            if cod_val <= 10:
                wqi_cod = 100
            elif cod_val <= 15:
                wqi_cod = 100 - ((cod_val - 10)/(15 - 10)) * (100 - 75)
            elif cod_val <= 30:
                wqi_cod = 75 - ((cod_val - 15)/(30 - 15)) * (75 - 50)
            elif cod_val <= 40:
                wqi_cod = 50 - ((cod_val - 30)/(40 - 30)) * (50 - 25)
            else:
                wqi_cod = 10

            # 5. WQI_NH4
            nh4_val = row['NH4+ (mg/l)']
            if nh4_val <= 0.1:
                wqi_nh4 = 100
            elif nh4_val < 0.2:
                wqi_nh4 = 100 - ((nh4_val - 0.3) / (0.6 - 0.3)) * (100 - 75)
            elif nh4_val < 0.5:
                wqi_nh4 = 75 - ((nh4_val - 0.6) / (0.9 - 0.6)) * (75 - 50)
            elif nh4_val < 1:
                wqi_nh4 = 50 - ((nh4_val - 0.9) / (5 - 0.9)) * (50 - 25)
            else:
                wqi_nh4 = 0

            # 6. WQI_NO3
            no3_val = row['NO3- (mg/l)']
            if no3_val <= 2:
                wqi_no3 = 100
            elif no3_val <= 5:
                wqi_no3 = (75 - 100) / (5 - 2) * (no3_val - 2) + 100
            elif no3_val <= 10:
                wqi_no3 = (50 - 75) / (10 - 5) * (no3_val - 5) + 75
            elif no3_val <= 15:
                wqi_no3 = (25 - 50) / (15 - 10) * (no3_val - 10) + 50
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
            elif po4_val >= 1:
                wqi_po4 = 10
            else:
                wqi_po4 = 100 - ((po4_val - 0.1)/(1 - 0.1)) * (100 - 10)

            # 9. WQI_Coliform
            coliform_val = row['Coliform (MPN/100ml)']
            if coliform_val <= 2500:
                wqi_coliform = 100
            elif coliform_val < 5000:
                wqi_coliform = (5000 - coliform_val) * 100 / 2500
            elif coliform_val < 7500:
                wqi_coliform = (7500 - coliform_val) * 50 / 2500
            elif coliform_val < 10000:
                wqi_coliform = (10000 - coliform_val) * 25 / 2500
            else:
                wqi_coliform = 0

            # Calculate Avg_GroupIV (average of 7 parameters)
            group_iv_params = [wqi_do, wqi_bod, wqi_cod, wqi_nh4, wqi_no3, wqi_no2, wqi_po4]
            avg_group_iv = sum(group_iv_params) / len(group_iv_params)

            # Calculate final WQI using the new formula
            base_for_power = (avg_group_iv**2) * wqi_coliform
            
            # Handle negative numbers in cube root
            term_powered = 0 
            if base_for_power >= 0:
                term_powered = base_for_power**(1/3)
            else:
                term_powered = np.sign(base_for_power) * (abs(base_for_power)**(1/3))

            final_wqi = (wqi_ph / 100.0) * term_powered

            # Debug info
            if not hasattr(WQICalculator, 'print_counter_full_wqi'):
                WQICalculator.print_counter_full_wqi = 0
            WQICalculator.print_counter_full_wqi += 1

            return final_wqi

        except Exception as e:
            print(f"Error calculating WQI: {str(e)}")
            return None

    def calculate_simple_wqi(self, row):
        """Calculate simple WQI with 4 parameters using exact Excel formula"""
        # Check if any required parameter is missing
        required_params = ['pH', 'COD (mg/l)', 'PO4 (mg/l)', 'Coliform (MPN/100ml)']
        if any(param not in row or pd.isna(row[param]) for param in required_params):
            return None

        try:
            # 1. pH (weight 0.25)
            ph = row['pH']
            if ph < 5.5:
                wqi_pH = 10
            elif ph < 6:
                wqi_pH = ((ph - 5.5)/(6 - 5.5)) * (100 - 10) + 10
            elif ph <= 8.5:
                wqi_pH = 100
            elif ph < 9:
                wqi_pH = 100 - ((ph - 8.5)/(9 - 8.5)) * (100 - 10)
            else:
                wqi_pH = 10
            wqi_pH *= 0.25

            # 2. COD (weight 0.35)
            cod = row['COD (mg/l)']
            if cod <= 10:
                wqi_COD = 100
            elif cod <= 15:
                wqi_COD = 100 - ((cod - 10)/(15 - 10)) * (100 - 75)
            elif cod <= 30:
                wqi_COD = 75 - ((cod - 15)/(30 - 15)) * (75 - 50)
            elif cod <= 40:
                wqi_COD = 50 - ((cod - 30)/(40 - 30)) * (50 - 25)
            else:
                wqi_COD = 10
            wqi_COD *= 0.35

            # 3. PO4 (weight 0.15)
            po4 = row['PO4 (mg/l)']
            if po4 <= 0.1:
                wqi_PO4 = 100
            elif po4 < 1:
                wqi_PO4 = 100 - ((po4 - 0.1)/(1 - 0.1)) * (100 - 10)
            else:
                wqi_PO4 = 10
            wqi_PO4 *= 0.15

            # 4. Coliform (weight 0.25)
            coliform = row['Coliform (MPN/100ml)']
            if coliform <= 2500:
                wqi_coliform = 100
            elif coliform <= 5000:
                wqi_coliform = (5000 - coliform) * 100 / 2500
            elif coliform <= 7500:
                wqi_coliform = (7500 - coliform) * 50 / 2500
            elif coliform <= 10000:
                wqi_coliform = (10000 - coliform) * 25 / 2500
            else:
                wqi_coliform = 0
            wqi_coliform *= 0.25

            # Calculate final WQI with normalization factor 0.866
            wqi = (wqi_pH + wqi_COD + wqi_PO4 + wqi_coliform) / 0.866
            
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
        
    def load_data(self):
        """
        Load water quality data from CSV file
        """
        self.df = pd.read_csv(self.data_path)
        return self.df
    
    def preprocess_data(self):
        """
        Preprocess data and calculate WQI
        """
        # Calculate WQI values
        self.df['WQI_Full'] = self.df.apply(self.wqi_calculator.calculate_full_wqi, axis=1)
        self.df['WQI_Simple'] = self.df.apply(self.wqi_calculator.calculate_simple_wqi, axis=1)
        
        # Add classification columns
        self.df['WQI_Full_Class'], self.df['WQI_Full_Class_Num'] = zip(*self.df['WQI_Full'].apply(self.wqi_calculator.classify_wqi))
        self.df['WQI_Simple_Class'], self.df['WQI_Simple_Class_Num'] = zip(*self.df['WQI_Simple'].apply(self.wqi_calculator.classify_wqi))
        
        # Select features
        features = [
            'pH', 'DO (mg/l)', 'BOD5 (mg/l)', 'COD (mg/l)', 
            'NH4+ (mg/l)', 'PO4 (mg/l)', 'TSS (mg/l)', 'Do duc (NTU)', 
            'Coliform (MPN/100ml)', 'Cl- (mg/l)'
        ]
        
        # Split data for training and testing
        X = self.df[features]
        y_full = self.df['WQI_Full']
        y_simple = self.df['WQI_Simple']
        
        self.X_train, self.X_test, self.y_train_full, self.y_test_full = train_test_split(
            X, y_full, test_size=0.2, random_state=42
        )
        _, _, self.y_train_simple, self.y_test_simple = train_test_split(
            X, y_simple, test_size=0.2, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        self.X_train_scaled = scaler.fit_transform(self.X_train)
        self.X_test_scaled = scaler.transform(self.X_test)
        
        # Save scaler for later use
        pickle.dump(scaler, open('models/scaler.pkl', 'wb'))
        
        return self.X_train, self.X_test, self.y_train_full, self.y_test_full, self.y_train_simple, self.y_test_simple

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
        Train different models and calculate feature importances
        """
        # Decision Tree
        dt = DecisionTreeRegressor(random_state=42)
        dt.fit(self.X_train, self.y_train)
        dt_importances = pd.Series(dt.feature_importances_, index=self.feature_names)
        self.feature_importances['decision_tree'] = dt_importances
        
        # Random Forest
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(self.X_train, self.y_train)
        rf_importances = pd.Series(rf.feature_importances_, index=self.feature_names)
        self.feature_importances['random_forest'] = rf_importances
        
        # Gradient Boosting
        gb = GradientBoostingRegressor(random_state=42)
        gb.fit(self.X_train, self.y_train)
        gb_importances = pd.Series(gb.feature_importances_, index=self.feature_names)
        self.feature_importances['gradient_boosting'] = gb_importances
        
        # XGBoost
        xgb_model = xgb.XGBRegressor(random_state=42)
        xgb_model.fit(self.X_train, self.y_train)
        xgb_importances = pd.Series(xgb_model.feature_importances_, index=self.feature_names)
        self.feature_importances['xgboost'] = xgb_importances
        
        # LightGBM with explicit feature names
        feature_names = [f'f{i}' for i in range(len(self.feature_names))]
        lgb_model = lgb.LGBMRegressor(random_state=42, feature_name=feature_names)
        lgb_model.fit(self.X_train.values, self.y_train)
        lgb_importances = pd.Series(lgb_model.feature_importances_, index=self.feature_names)
        self.feature_importances['lightgbm'] = lgb_importances
        
        # Store models
        self.models['decision_tree'] = dt
        self.models['random_forest'] = rf
        self.models['gradient_boosting'] = gb
        self.models['xgboost'] = xgb_model
        self.models['lightgbm'] = lgb_model
        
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
            ('gradient_boosting', GradientBoostingRegressor),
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
        Apply Bayesian Model Averaging to combine predictions
        """
        if self.best_features is None:
            _, _ = self.select_optimal_features()
            
        X_test_best = self.X_test[self.best_features]
        
        # Get predictions from all models
        predictions = {}
        errors = {}
        
        for name, model in optimized_models.items():
            try:
                if name == 'lightgbm':
                    # Convert to numpy array for LightGBM
                    pred = model.predict(X_test_best.values)
                else:
                    pred = model.predict(X_test_best)
                predictions[name] = pred
                errors[name] = mean_squared_error(self.y_test, pred)
            except Exception as e:
                print(f"Warning: Error predicting with {name} model: {str(e)}")
                continue
        
        if not predictions:
            raise ValueError("No valid predictions from any model")
        
        # Convert errors to weights (smaller error = higher weight)
        total_error = sum(1/e for e in errors.values())
        weights = {name: (1/error)/total_error for name, error in errors.items()}
        
        # Weighted average of predictions
        weighted_pred = np.zeros_like(self.y_test, dtype=float)
        for name, pred in predictions.items():
            weighted_pred += weights[name] * pred
        
        # Calculate metrics for ensemble
        rmse = np.sqrt(mean_squared_error(self.y_test, weighted_pred))
        mae = mean_absolute_error(self.y_test, weighted_pred)
        r2 = r2_score(self.y_test, weighted_pred)
        
        bma_results = {
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'Weights': weights
        }
        
        return weighted_pred, bma_results

class WQIPredictionModel:
    """
    Class to build and train WQI prediction models
    """
    def __init__(self, data_processor):
        self.data_processor = data_processor
        self.models_full = {}
        self.models_simple = {}
        self.bma_full = None
        self.bma_simple = None
        
        # Create models directory if it doesn't exist
        if not os.path.exists('models'):
            os.makedirs('models')
    
    def train_models(self):
        """
        Train all models for both full and simple WQI
        """
        # Prepare data
        X_train = self.data_processor.X_train
        X_test = self.data_processor.X_test
        y_train_full = self.data_processor.y_train_full
        y_test_full = self.data_processor.y_test_full
        y_train_simple = self.data_processor.y_train_simple
        y_test_simple = self.data_processor.y_test_simple
        
        # Train models for full WQI
        print("Training models for full WQI...")
        self.bma_full = BayesianModelAveraging(X_train, X_test, y_train_full, y_test_full)
        self.bma_full.train_models()
        best_features_full, importances_full = self.bma_full.select_optimal_features()
        print(f"Best features for full WQI: {best_features_full}")
        
        # Evaluate models for full WQI
        results_full = self.bma_full.evaluate_models()
        optimized_models_full = self.bma_full.retrain_with_best_features()
        _, bma_results_full = self.bma_full.bayesian_model_averaging(optimized_models_full)
        
        # Train models for simple WQI
        print("\nTraining models for simple WQI...")
        self.bma_simple = BayesianModelAveraging(X_train, X_test, y_train_simple, y_test_simple)
        self.bma_simple.train_models()
        best_features_simple, importances_simple = self.bma_simple.select_optimal_features()
        print(f"Best features for simple WQI: {best_features_simple}")
        
        # Evaluate models for simple WQI
        results_simple = self.bma_simple.evaluate_models()
        optimized_models_simple = self.bma_simple.retrain_with_best_features()
        _, bma_results_simple = self.bma_simple.bayesian_model_averaging(optimized_models_simple)
        
        # Save best models
        for name, model in optimized_models_full.items():
            with open(f'models/full_wqi_{name}.pkl', 'wb') as f:
                pickle.dump(model, f)
                
        for name, model in optimized_models_simple.items():
            with open(f'models/simple_wqi_{name}.pkl', 'wb') as f:
                pickle.dump(model, f)
        
        # Save BMA weights
        with open('models/bma_weights_full.pkl', 'wb') as f:
            pickle.dump(bma_results_full['Weights'], f)
            
        with open('models/bma_weights_simple.pkl', 'wb') as f:
            pickle.dump(bma_results_simple['Weights'], f)
        
        # Print results
        print("\nFull WQI Model Results:")
        for name, metrics in results_full.items():
            print(f"{name}: RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}, R2={metrics['R2']:.4f}")
        print(f"BMA Ensemble: RMSE={bma_results_full['RMSE']:.4f}, MAE={bma_results_full['MAE']:.4f}, R2={bma_results_full['R2']:.4f}")
        
        print("\nSimple WQI Model Results:")
        for name, metrics in results_simple.items():
            print(f"{name}: RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}, R2={metrics['R2']:.4f}")
        print(f"BMA Ensemble: RMSE={bma_results_simple['RMSE']:.4f}, MAE={bma_results_simple['MAE']:.4f}, R2={bma_results_simple['R2']:.4f}")
        
        # Plotting feature importances with proper cleanup
        plt.close('all')  # Clean up any existing figures
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Plot full WQI importances
        importances_full.sort_values().plot(kind='barh', ax=ax1)
        ax1.set_title('Feature Importances for Full WQI')
        
        # Plot simple WQI importances
        importances_simple.sort_values().plot(kind='barh', ax=ax2)
        ax2.set_title('Feature Importances for Simple WQI')
        
        plt.tight_layout()
        
        # Save and clean up
        plt.savefig('feature_importances.png', bbox_inches='tight', dpi=300)
        plt.close(fig)  # Close the current figure
        plt.close('all')  # Ensure all figures are closed
        
        return {
            'full_wqi': {
                'models': optimized_models_full,
                'results': results_full,
                'bma_results': bma_results_full,
                'best_features': best_features_full
            },
            'simple_wqi': {
                'models': optimized_models_simple,
                'results': results_simple,
                'bma_results': bma_results_simple,
                'best_features': best_features_simple
            }
        }
    
    def predict(self, input_data, wqi_type='full'):
        """
        Make a prediction using the trained models
        """
        try:
            # Xác định loại WQI và tải các file tương ứng
            model_prefix = 'full_wqi' if wqi_type == 'full' else 'simple_wqi'
            weights_file = f'bma_weights_{wqi_type}.pkl'
            features_file = f'best_features_{wqi_type}.pkl'
            
            # Tải các thành phần cần thiết
            try:
                with open(f'models/{features_file}', 'rb') as f:
                    best_features = pickle.load(f)
            except:
                # Fallback to old features file
                with open('models/best_features.pkl', 'rb') as f:
                    best_features = pickle.load(f)
            
            with open('models/scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            
            with open(f'models/{weights_file}', 'rb') as f:
                weights = pickle.load(f)
            
            # Tải các mô hình
            models = {}
            for model_name in ['decision_tree', 'random_forest', 'gradient_boosting', 'xgboost', 'lightgbm']:
                with open(f'models/{model_prefix}_{model_name}.pkl', 'rb') as f:
                    models[model_name] = pickle.load(f)
            
            # Kiểm tra dữ liệu đầu vào dựa trên loại WQI
            if wqi_type == 'full':
                required_params = ['pH', 'DO (mg/l)', 'BOD5 (mg/l)', 'COD (mg/l)', 'NH4+ (mg/l)', 
                                'PO4 (mg/l)', 'TSS (mg/l)', 'Do duc (NTU)', 'Cl- (mg/l)', 'Coliform (MPN/100ml)']
            else:  # simple WQI
                required_params = ['pH', 'BOD5 (mg/l)', 'PO4 (mg/l)', 'Coliform (MPN/100ml)']

            # Đảm bảo chỉ sử dụng các đặc trưng cần thiết
            input_features = pd.DataFrame([input_data])[best_features]
            
            # Scale the features
            input_scaled = scaler.transform(input_features)
            
            # Make predictions
            predictions = {}
            for name, model in models.items():
                try:
                    if name == 'lightgbm':
                        # Ensure feature names match exactly with what was used during training
                        feature_names = [f'f{i}' for i in range(len(best_features))]
                        pred = model.predict(input_scaled.astype(np.float32), feature_name=feature_names)
                    else:
                        pred = model.predict(input_scaled)
                    predictions[name] = pred[0]
                except Exception as e:
                    print(f"Lỗi khi dự báo với mô hình {name}: {str(e)}")
                    continue

            if not predictions:
                raise ValueError("Không có dự báo hợp lệ từ bất kỳ mô hình nào")

            # Calculate weighted average
            valid_weights = {name: weights[name] for name in predictions.keys()}
            total_weight = sum(valid_weights.values())
            normalized_weights = {name: w/total_weight for name, w in valid_weights.items()}
            
            weighted_pred = sum(normalized_weights[name] * pred 
                              for name, pred in predictions.items())
            
            # Ensure result is within valid range
            weighted_pred = max(0, min(100, weighted_pred))

            # Classify result
            wqi_calculator = WQICalculator()
            classification, class_num = wqi_calculator.classify_wqi(weighted_pred)

            return {
                'wqi': weighted_pred,
                'classification': classification,
                'class_num': class_num,
                'individual_predictions': predictions,
                'weights_used': normalized_weights
            }

        except Exception as e:
            raise ValueError(f"Lỗi khi dự báo WQI: {str(e)}")

    def predict_wqi_for_dates(self, input_data, dates, models, weights, best_features, scaler, wqi_type='simple'):
        """Predict WQI values with more realistic variations"""
        results = []
        
        # Base variation ranges for parameters (percentage of original value)
        variation_ranges = {
            'pH': 0.05,  # ±5%
            'COD (mg/l)': 0.15,  # ±15%
            'PO4 (mg/l)': 0.20,  # ±20%
            'TSS (mg/l)': 0.25,  # ±25%
            'NH4+ (mg/l)': 0.20,  # ±20%
            'DO (mg/l)': 0.15,  # ±15%
            'BOD5 (mg/l)': 0.15,  # ±15%
            'Do duc (NTU)': 0.25,  # ±25%
            'Coliform (MPN/100ml)': 0.30,  # ±30%
            'Cl- (mg/l)': 0.15  # ±15%
        }

        for date in dates:
            perturbed_data = input_data.copy()
            
            # Add realistic variations to each parameter
            for param, value in perturbed_data.items():
                if param in variation_ranges:
                    variation = variation_ranges[param]
                    # Generate random variation within range
                    factor = 1 + random.uniform(-variation, variation)
                    perturbed_data[param] = max(0, value * factor)

            # Prepare features for model prediction
            features_df = pd.DataFrame([perturbed_data])
            features_for_model = features_df[best_features].fillna(0)
            scaled_features = scaler.transform(features_for_model)

            # Get predictions from each model
            predictions = {}
            for name, model in models.items():
                if name == 'lightgbm':
                    pred = model.predict(features_for_model.values)[0]
                else:
                    pred = model.predict(scaled_features)[0]
                predictions[name] = pred

            # Calculate weighted average prediction
            weighted_pred = sum(pred * weights[name] 
                             for name, pred in predictions.items())

            # Ensure prediction is within realistic bounds
            weighted_pred = max(0, min(100, weighted_pred))

            # Get classification
            classification, _ = self.classify_wqi(weighted_pred)

            # Store results
            result = {
                'Ngày': date.strftime('%d/%m/%Y'),
                'WQI Dự Báo (từ các chỉ số dưới)': round(weighted_pred, 2),
                'Phân Loại (từ các chỉ số dưới)': classification
            }

            # Add perturbed parameter values to result
            for param in perturbed_data:
                if param in best_features:
                    result[param] = round(perturbed_data[param], 2)

            results.append(result)

        return results

def main():
    # Initialize data processor
    data_path = 'd:/CODE/GIT_AI/Workplace/NUOC/DATA New/water_index.csv'
    processor = WQIDataProcessor(data_path)
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    processor.load_data()
    processor.preprocess_data()
    
    # Initialize and train prediction model
    print("Training prediction models...")
    model = WQIPredictionModel(processor)
    model.train_models()
    
    print("\nTraining completed. Models saved in 'models' directory.")
    
if __name__ == "__main__":
    main()
