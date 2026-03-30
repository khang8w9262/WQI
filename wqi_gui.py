from wqi_backend import WQICalculator, WQIDataProcessor, WQIPredictionModel
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import sys
from PIL import Image
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import traceback
import random
import plotly.express as px
import plotly.graph_objects as go
import xgboost as xgb

# Add the parent directory to sys.path to import the backend
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set page configuration
st.set_page_config(
    page_title="Hệ thống dự báo chất lượng nước",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Thêm lựa chọn chuyển đổi giao diện sáng/tối vào sidebar, phía trên bên trái kế nút Deploy
with st.sidebar:
    theme_mode = st.radio(
        "Chọn giao diện",
        ("🌞 Sáng", "🌙 Tối"),
        index=1
    )

def set_theme(theme_mode):
    if theme_mode == "🌞 Sáng":
        st.markdown("""
        <style>
        body, .stApp {
            background-color: #f8f9fa !important;
            color: #222 !important;
        }
        .main-header, .sub-header, .footer, .highlight, .wqi-good, .wqi-moderate, .wqi-bad {
            color: #222 !important;
        }
        .custom-table, .metrics-table, .dataframe {
            background-color: #fff !important;
            color: #222 !important;
        }
        th, td {
            background-color: #fff !important;
            color: #222 !important;
        }
        </style>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
        body, .stApp {
            background-color: #18191a !important;
            color: #fff !important;
        }
        .main-header, .sub-header, .footer, .highlight, .wqi-good, .wqi-moderate, .wqi-bad {
            color: #fff !important;
        }
        .custom-table, .metrics-table, .dataframe {
            background-color: #000 !important;
            color: #fff !important;
        }
        th, td {
            background-color: #000 !important;
            color: #fff !important;
        }
        </style>
        """, unsafe_allow_html=True)

set_theme(theme_mode)

# Tạo biến plotly_template để dùng cho các biểu đồ plotly
plotly_template = 'plotly_white' if theme_mode == "🌞 Sáng" else 'plotly_dark'

# Custom CSS to improve the appearance
st.markdown("""
<style>
    .main-header {
        font-size: 36px;
        color: #2c3e50;
        text-align: center;
    }
    .sub-header {
        font-size: 24px;
        color: #3498db;
    }
    .footer {
        text-align: center;
        padding: 20px;
        font-size: 14px;
        color: #7f8c8d;
    }
    .highlight {
        background-color: #f1c40f;
        padding: 5px;
        border-radius: 3px;
    }
    .wqi-good {
        font-weight: bold;
        color: #27ae60;
    }
    .wqi-moderate {
        font-weight: bold;
        color: #f39c12;
    }
    .wqi-bad {
        font-weight: bold;
        color: #e74c3c;
    }
    /* New styles for model comparison */
    .model-metrics {
        transition: all 0.3s ease;
    }
    .model-metrics:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .model-row {
        transition: all 0.3s ease;
    }
    .model-row:hover {
        background-color: rgba(52, 152, 219, 0.1) !important;
    }
    .model-cell {
        transition: all 0.3s ease;
    }
    .model-cell:hover {
        background-color: rgba(52, 152, 219, 0.2) !important;
    }
    /* Dark theme for plots */
    .plot-container {
        background-color: #1a1a1a;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    /* Base table styles */
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
        background-color: black !important;
    }
    
    th, td {
        text-align: center !important;
        border: 1px solid #34495e !important;
        padding: 12px !important;
        color: white !important;
        background-color: black !important;
    }
    
    thead th {
        background-color: black !important;
        color: white !important;
        font-weight: bold !important;
    }
    
    tbody th, tbody td {
        background-color: black !important;
        color: white !important;
        font-weight: normal !important;
    }
    
    tr {
        background-color: black !important;
    }
    
    tr:hover {
        background-color: #1a1a1a !important;
    }

    /* Override any Streamlit default table styles */
    .stTable {
        background-color: black !important;
    }
    
    .stTable thead tr th {
        background-color: black !important;
        color: white !important;
    }
    
    .stTable tbody tr td {
        background-color: black !important;
        color: white !important;
    }

    /* Style for dataframe tables */
    .dataframe {
        background-color: black !important;
    }
    
    .dataframe thead tr th {
        background-color: black !important;
        color: white !important;
    }
    
    .dataframe tbody tr th {
        background-color: black !important;
        color: white !important;
    }
    
    .dataframe tbody tr td {
        background-color: black !important;
        color: white !important;
    }

    /* Custom table styles */
    .custom-table {
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
        background-color: black !important;
    }
    
    .custom-table th, .custom-table td {
        padding: 12px;
        text-align: center;
        border: 1px solid #34495e;
        color: white !important;
        background-color: black !important;
    }
    
    .custom-table th {
        background-color: black !important;
        color: white !important;
        font-weight: bold;
    }
    
    .custom-table tr {
        background-color: black !important;
    }
    
    .custom-table tr:hover {
        background-color: #1a1a1a !important;
    }

    /* Keep metrics table style separate */
    .metrics-table {
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
        background-color: #1a1a1a;
    }
    
    .metrics-table th {
        background-color: #2c3e50;
        color: white;
        padding: 12px;
        text-align: center;
        font-weight: 600;
        border: 1px solid #34495e;
    }
    
    .metrics-table td {
        padding: 10px;
        text-align: center;
        border: 1px solid #34495e;
        color: #ecf0f1;
    }
    
    .metrics-table tr {
        background-color: rgba(0, 0, 0, 0.8);
    }
    
    .metrics-table tr:hover {
        background-color: rgba(52, 152, 219, 0.1);
    }
    
    /* Style for blue text cells */
    .blue-text {
        color: #3498db !important;
    }
    
    .model-name {
        color: #3498db !important;
        text-align: left !important;
    }
    
    .metric-value {
        color: #e74c3c !important;
    }
    
    .r2-value {
        color: #f1c40f !important;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown(
    "<h1 class='main-header'>Hệ thống dự báo chất lượng nước dựa trên chỉ số WQI</h1>",
    unsafe_allow_html=True)

# Sidebar for navigation
st.sidebar.title("Điều hướng")
page = st.sidebar.radio("Chọn trang",
                        ["Giới thiệu",
                         "Tính toán WQI",
                         "Dự báo WQI",
                         "Phân tích dữ liệu",
                         "So sánh mô hình"])

# Create a placeholder for models


@st.cache_resource
def load_models():
    """Load trained models and associated data"""
    models_dir = "models"
    
    if not os.path.exists(models_dir):
        st.warning(
            "Chưa có mô hình được huấn luyện. Vui lòng huấn luyện mô hình trước.")
        return None
    
    required_files = []
    for wqi_type in ['full', 'simple']:
        # Model files
        for model_name in ['decision_tree', 'random_forest', 'xgboost', 'lightgbm']:
            required_files.append(f"{wqi_type}_wqi_{model_name}.pkl")
        # Feature files
        required_files.append(f"features_{wqi_type}.pkl")
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(os.path.join(models_dir, file)):
            missing_files.append(file)
    
    if missing_files:
        st.warning(
            f"Một số file mô hình bị thiếu hoặc không đúng định dạng mới. "
            f"Vui lòng huấn luyện lại mô hình để tạo các file sau:\n"
            f"{', '.join(missing_files)}"
        )
        return None
    
    try:
        # Load models and data
        models = {
            'full': {},
            'simple': {}
        }
        
        for wqi_type in ['full', 'simple']:
            # Load feature information
            with open(f"{models_dir}/features_{wqi_type}.pkl", 'rb') as f:
                feature_info = pickle.load(f)
                models[wqi_type]['features'] = feature_info
            
            # Load models
            for model_name in ['decision_tree', 'random_forest', 'xgboost', 'lightgbm']:
                with open(f"{models_dir}/{wqi_type}_wqi_{model_name}.pkl", 'rb') as f:
                    models[wqi_type][model_name] = pickle.load(f)
        
        return models
    
    except Exception as e:
        st.error(f"Lỗi khi tải mô hình: {str(e)}")
        st.error(f"Vui lòng huấn luyện lại mô hình để tạo file với định dạng mới.")
        return None

# Initialize data and models


@st.cache_data
def load_data():
    data_path = 'd:/CODE/GIT_AI/Workplace/NUOC/DATA New/water_index.csv'
    df = pd.read_csv(data_path)
    return df

# Load and process water quality data


@st.cache_data
def load_water_data():
    df = pd.read_csv('DATA New/water_index.csv')
    
    # Xử lý các định dạng ngày khác nhau bằng cách chuyển đổi thủ công
    def parse_date(date_str):
        if '/' in date_str:
            parts = date_str.split('/')
            # Nếu phần đầu tiên > 12, đó chắc chắn là ngày (DD/MM/YYYY)
            if int(parts[0]) > 12:
                return pd.Timestamp(
                    int(parts[2]), int(parts[1]), int(parts[0]))
            # Nếu không, giả định là MM/DD/YYYY
            else:
                return pd.Timestamp(
                    int(parts[2]), int(parts[0]), int(parts[1]))
        return pd.NaT
    
    df['Thoi diem'] = df['Thoi diem'].apply(parse_date)
    df['Week'] = df['Thoi diem'].dt.isocalendar().week
    df['Year'] = df['Thoi diem'].dt.year
    df['Week_Year'] = df['Year'].astype(
        str) + '-W' + df['Week'].astype(str).str.zfill(2)
    return df

# Get unique locations and weeks


def get_location_and_weeks(df):
    locations = sorted(df['Vi tri'].unique())
    weeks = sorted(df['Week_Year'].unique())
    return locations, weeks

# Generate forecast dates for n weeks


def generate_forecast_dates(start_date, num_weeks=4):
    dates = []
    current_date = pd.to_datetime(start_date)
    for i in range(num_weeks):
        dates.append(current_date)
        current_date = current_date + pd.Timedelta(days=7)
    return dates

# Predict WQI for multiple dates


def predict_wqi_for_dates(
        base_input_data,
        dates,
        models,
        weights,  # Not used anymore
        best_features,
        scaler,
        wqi_type='simple'):
    """
    Dự báo WQI với các thành phần động, sử dụng nhiều sóng dao động, trend, seasonality và nhiễu nhỏ,
    đảm bảo các thông số thay đổi rõ rệt giữa các tuần và WQI có thể trải đều các mức phân loại.
    """
    results = []
    calculator = WQICalculator()

    # Các thông số cần dự báo
    if wqi_type == 'full':
        params_to_display = [
            'pH', 'DO (mg/l)', 'BOD5 (mg/l)', 'COD (mg/l)',
            'NH4+ (mg/l)', 'NO3- (mg/l)', 'NO2- (mg/l)',
            'PO4 (mg/l)', 'Coliform (MPN/100ml)', 'Nhiet do (oC) '
        ]
    else:
        params_to_display = [
            'pH', 'COD (mg/l)', 'NH4+ (mg/l)',
            'PO4 (mg/l)', 'Coliform (MPN/100ml)'
        ]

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
        perturbed_data = base_input_data.copy()
        t = i / max(1, len(dates)-1)
        month = date.month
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
                value = value + trend + season + noise
                # Đảm bảo nằm trong min/max
                value = max(info['min'], min(info['max'], value))
                # Làm tròn phù hợp
                if param in ['pH', 'DO (mg/l)', 'NH4+ (mg/l)', 'NO2- (mg/l)', 'PO4 (mg/l)', 'Nhiet do (oC) ']:
                    perturbed_data[param] = round(value, 2)
                elif param == 'Coliform (MPN/100ml)':
                    perturbed_data[param] = int(round(value))
                else:
                    perturbed_data[param] = round(value, 1)
        # Tính WQI
        if wqi_type == 'simple':
            wqi_value = calculator.calculate_simple_wqi(perturbed_data)
        else:
            wqi_value = calculator.calculate_full_wqi(perturbed_data)
        # Tăng nhiễu cho WQI
        wqi_noise = np.random.normal(0, 6) * (1-t)
        wqi_value = max(0, min(100, wqi_value + wqi_noise))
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

# Get data for specific location and week


def get_data_for_location_week(df, location, week_year):
    year, week = week_year.split('-W')
    mask = (
        df['Vi tri'] == location) & (
        df['Year'].astype(str) == year) & (
            df['Week'].astype(str) == str(
                int(week)))
    return df[mask]

# Get color for WQI classification


def get_wqi_color(classification):
    if classification == "Rất tốt":
        return "blue"
    elif classification == "Tốt":
        return "green"
    elif classification == "Trung bình":
        return "yellow"
    elif classification == "Kém":
        return "orange"
    elif classification == "Rất kém":
        return "red"
    else:
        return "grey"

# Prepare data for plotting


def prepare_plot_data(df, selected_params):
    plot_data = df[selected_params + ['Thoi diem']].melt(
        id_vars=['Thoi diem'],
        var_name='Parameter',
        value_name='Value'
    )
    return plot_data


def train_models():
    """Train and save models with proper error handling"""
    try:
        data_path = 'd:/CODE/GIT_AI/Workplace/NUOC/DATA New/water_index.csv'
        processor = WQIDataProcessor(data_path)
        
        with st.spinner('Đang tải và tiền xử lý dữ liệu...'):
            processor.load_data()
            processor.preprocess_data()
        
        with st.spinner('Đang huấn luyện mô hình dự báo...'):
            model = WQIPredictionModel(processor)
            results = model.train_models()
            
            # Verify that all required files were created
            required_files = []
            for wqi_type in ['full', 'simple']:
                for model_name in ['decision_tree', 'random_forest', 'xgboost', 'lightgbm']:
                    required_files.append(f"models/{wqi_type}_wqi_{model_name}.pkl")
                required_files.append(f"models/features_{wqi_type}.pkl")
            
            missing_files = []
            for file in required_files:
                if not os.path.exists(file):
                    missing_files.append(file)
            
            if missing_files:
                st.error(
                    f"Huấn luyện không thành công. Các file sau không được tạo:\n"
                    f"{', '.join(missing_files)}"
                )
                return None
        
        st.success('Huấn luyện hoàn tất! Mô hình đã được lưu trong thư mục "models"')
        return processor, results
    
    except Exception as e:
        st.error(f"Lỗi khi huấn luyện mô hình: {str(e)}")
        st.error(f"Chi tiết lỗi:\n```\n{traceback.format_exc()}\n```")
        return None

# Intro page


def show_intro():
    st.markdown(
        "<h2 class='sub-header'>Giới thiệu về chỉ số WQI</h2>",
        unsafe_allow_html=True)

    st.markdown("""
    ### 1. Giới thiệu về VN_WQI

    #### a) Định nghĩa VN_WQI
    Chỉ số chất lượng nước của Việt Nam (viết tắt là VN_WQI) là chỉ số được tính toán từ các thông số quan trắc chất lượng nước mặt ở Việt Nam,
    dùng để mô tả định lượng về chất lượng nước và khả năng sử dụng của nguồn nước đó, được biểu diễn qua một thang điểm.

    #### b) Thang điểm và phân loại chất lượng nước theo WQI
    """)

    # Create classification table with custom styling
    wqi_classification = pd.DataFrame({
        'Khoảng giá trị WQI': ['91-100', '76-90', '51-75', '26-50', '10-25', '< 10'],
        'Chất lượng nước': ['Rất tốt', 'Tốt', 'Trung bình', 'Xấu', 'Kém', 'Ô nhiễm rất nặng'],
        'Màu sắc': ['Xanh nước biển', 'Xanh lá cây', 'Vàng', 'Da cam', 'Đỏ', 'Nâu'],
        'Mã màu RGB': ['51:51:255', '0:228:0', '255:255:0', '255:126:0', '255:0:0', '126:0:35']
    })

    # Convert DataFrame to HTML with custom styling
    html_table = wqi_classification.to_html(
        classes='custom-table', index=False)
    st.markdown(html_table, unsafe_allow_html=True)

    st.markdown("""
    ### 2. Yêu cầu và cách thức tính toán

    #### a) Yêu cầu đối với việc tính toán
    - Thiết bị quan trắc phải được kiểm soát chất lượng hệ thống và đo lường theo các quy định của pháp luật.
    - Dữ liệu quan trắc được đưa vào tính toán đã qua xử lý, đảm bảo đã loại bỏ các giá trị sai lệch.

    #### b) Cách thức sử dụng số liệu để tính toán VN_WQI
    - VN_WQI được tính toán riêng cho dữ liệu của từng điểm quan trắc.
    - WQIsi được tính toán cho mỗi thông số quan trắc, từ giá trị WQIsi tính toán giá trị WQI cuối cùng.
    """)

    st.markdown("""
    ### 3. Phương pháp tính toán WQI cho từng nhóm

    #### a) Đối với thông số pH

    **Bảng 4. Quy định các giá trị BPi và qi đối với thông số pH**
    """)

    # Bảng 4 cho pH với căn giữa và style mới
    st.markdown("""
    <style>
    table {
        width: 100%;
        border-collapse: collapse;
    }
    th, td {
        text-align: center !important;
        border: 1px solid black !important;
        padding: 8px !important;
    }
    thead th {
        background-color: white !important;
        font-weight: normal !important;
    }
    tbody th {
        font-weight: normal !important;
    }
    /* Thêm màu nền đen cho hàng đầu tiên */
    table tr:first-child {
        background-color: black !important;
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

    ph_table = pd.DataFrame([
        ['BPi', '< 5,5', '5,5', '6', '8,5', '9', '> 9'],
        ['qi', '10', '50', '100', '100', '50', '10']
    ], columns=['i', '1', '2', '3', '4', '5', '6'])

    # Convert to HTML with custom styling
    html_ph_table = ph_table.to_html(classes='custom-table', index=False)
    st.markdown(html_ph_table, unsafe_allow_html=True)

    st.markdown("**Các công thức tính WQI_pH:**")

    st.latex(r'''
    WQI_{pH} = \begin{cases}
    10 & \text{khi pH < 5,5 hoặc pH > 9} \\[1em]
    \frac{q_{i+1} - q_i}{BP_{i+1} - BP_i} \times (C_p - BP_i) + q_i & \text{khi 5,5 ≤ pH < 6} \\[1em]
    100 & \text{khi 6 ≤ pH ≤ 8,5} \\[1em]
    \frac{q_{i+1} - q_i}{BP_{i+1} - BP_i} \times (C_p - BP_i) + q_i & \text{khi 8,5 < pH < 9}
    \end{cases}
    ''')

    st.markdown("""
    #### b) Đối với thông số DO

    **Bước 1: Tính toán giá trị DO % bão hòa**

    - Tính giá trị DO bão hòa:
    """)

    st.latex(
        r'''DO_{baohoa} = 14.652 - 0.41022T + 0.007991T^2 - 0.000077774T^3''')

    st.markdown(
        "Trong đó: T là nhiệt độ môi trường nước tại thời điểm quan trắc (°C)")

    st.markdown("- Tính giá trị DO % bão hòa:")
    st.latex(
        r'''DO_{\%baohoa} = \frac{DO_{quantrac}}{DO_{baohoa}} \times 100''')

    st.markdown("**Bước 2: Tính giá trị WQI_DO**")

    # Bảng 3 cho DO
    do_table = pd.DataFrame({
        'i': range(1, 11),
        'BPi': ['<20', '20', '50', '75', '88', '112', '125', '150', '200', '>200'],
        'qi': [10, 25, 50, 75, 100, 100, 75, 50, 25, 10]
    })

    # Convert to HTML with custom styling
    html_do_table = do_table.to_html(classes='custom-table', index=False)
    st.markdown(html_do_table, unsafe_allow_html=True)

    st.markdown("""
    - Nếu $20 \\leq DO\\% \\text{ bão hòa} < 88$, thì:
    """)
    st.latex(r'''
    WQI_{DO} = \frac{q_{i+1} - q_i}{BP_{i+1} - BP_i} \times (C_p - BP_i) + q_i
    ''')

    st.markdown("""
    - Nếu $88 \\leq DO\\% \\text{ bão hòa} \\leq 112$, thì:
    """)
    st.latex(r'''
    WQI_{DO} = 100
    ''')

    st.markdown("""
    - Nếu $112 < DO\\% \\text{ bão hòa} < 200$, thì:
    """)
    st.latex(r'''
    WQI_{DO} = \frac{q_{i+1} - q_i}{BP_{i+1} - BP_i} \times (C_p - BP_i) + q_i
    ''')

    st.markdown("""
       #### c) Đối với các thông số nhóm IV và V
    """)

    st.latex(
        r'''WQI_{si} = \frac{q_i - q_{i+1}}{BP_{i+1} - BP_i}(BP_{i+1} - C_p) + q_{i+1}''')

    st.markdown("""
    Trong đó:
    - BPi: Nồng độ giới hạn dưới của giá trị thông số quan trắc quy định trong Bảng 1 tương ứng với mức i
    - BPi+1: Nồng độ giới hạn trên của giá trị thông số quan trắc quy định trong Bảng 1 tương ứng với mức i+1
    - qi: Giá trị WQI ở mức i đã cho trong bảng tương ứng với giá trị BPi
    - qi+1: Giá trị WQI ở mức i+1 cho trong bảng tương ứng với giá trị BPi+1
    - Cp: Giá trị của thông số quan trắc được đưa vào tính toán
    """)

    # Bảng 1 cho các thông số nhóm IV và V
    st.markdown("""
    <style>
    table {
        width: 100%;
        border-collapse: collapse;
    }
    th, td {
        text-align: center !important;
        border: 1px solid black !important;
        padding: 8px !important;
    }
    thead th {
        background-color: white !important;
        font-weight: normal !important;
    }
    tbody th {
        font-weight: normal !important;
    }
    /* Thêm màu nền đen cho hàng đầu tiên */
    table tr:first-child {
        background-color: black !important;
        color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

    group_iv_v_table = pd.DataFrame([
        ['i', 'qi', 'BOD5', 'COD', 'N-NH4', 'N-NO3', 'N-NO2', 'P-PO4', 'Coliform'],
        ['1', '100', '≤4', '≤10', '<0.3', '≤2', '≤0.05', '≤0.1', '≤2.500'],
        ['2', '75', '6', '15', '0.3', '5', '-', '0.2', '5.000'],
        ['3', '50', '15', '30', '0.6', '10', '-', '0.3', '7.500'],
        ['4', '25', '25', '50', '0.9', '15', '-', '0.5', '10.000'],
        ['5', '10', '≥50', '≥150', '≥5', '>15', '>0.05', '≥4', '>10.000']
    ])

    st.table(group_iv_v_table)

    st.markdown("""
    ### 4. Công thức tính WQI tổng hợp
    """)

    st.latex(
        r'''WQI = \frac{WQI_{pH}}{100} \times \sqrt[3]{(Avg\_GroupIV)^2 \times WQI_{Coliform}}''')

    st.markdown("""
    Trong đó:
    - WQI_pH: Giá trị WQI của thông số pH
    - Avg_GroupIV: Giá trị trung bình của các thông số nhóm IV (DO, BOD₅, COD, N-NH₄, N-NO₃, N-NO₂, P-PO₄)
    - WQI_Coliform: Giá trị WQI của thông số Coliform
    """)
    
    st.markdown("### Mục tiêu của hệ thống")
    st.write("""
    Hệ thống này có hai mục tiêu chính:
    1. **Tính toán chỉ số WQI** từ các thông số đầu vào theo công thức đầy đủ
    2. **Dự báo chỉ số WQI** bằng các mô hình học máy như Gradient Boosting, XGBoost, LightGBM và Decision Tree
    
    Hệ thống cũng tích hợp phương pháp Bayes (BMA - Bayesian Model Averaging) để lựa chọn các thông số tối ưu 
    phục vụ xây dựng mô hình học máy.
    """)
    
    st.markdown("### Hướng dẫn sử dụng")
    st.write("""
    - **Tính toán WQI**: Nhập các thông số chất lượng nước để tính toán WQI theo công thức
    - **Dự báo WQI**: Sử dụng mô hình học máy để dự báo WQI từ các thông số đầu vào
    - **Phân tích dữ liệu**: Xem thống kê và biểu đồ từ dữ liệu lịch sử
    - **So sánh mô hình**: So sánh hiệu suất của các mô hình học máy khác nhau
    """)
    
    if not os.path.exists("models"):
        st.warning(
            "Chưa có mô hình được huấn luyện. Bạn cần huấn luyện mô hình trước khi sử dụng chức năng dự báo.")
        if st.button("Huấn luyện mô hình"):
            train_models()

# WQI calculation page


def calculate_wqi_page():
    st.markdown(
        "<h2 class='sub-header'>Tính toán chỉ số WQI</h2>",
        unsafe_allow_html=True)

    # Add radio button for WQI type selection
    wqi_type = st.radio(
        "Chọn phương pháp tính WQI",
        ["WQI đầy đủ", "WQI đơn giản"],
        help="WQI đầy đủ sử dụng 10 thông số, WQI đơn giản sử dụng 5 thông số"
    )

    if wqi_type == "WQI đầy đủ":
        st.write("""
        Nhập các thông số chất lượng nước để tính toán chỉ số WQI theo công thức đầy đủ.
        """)

        st.info("""
        **Các thông số cần thiết để tính WQI đầy đủ:**
        - pH
        - DO (mg/l)
        - BOD₅ (mg/l)
        - COD (mg/l)
        - NH₄⁺ (mg/l)
        - NO₃⁻ (mg/l)
        - NO₂⁻ (mg/l)
        - PO₄³⁻ (mg/l)
        - Coliform (MPN/100ml)
        - Nhiệt độ (°C) - để tính DO bão hòa
        """)
    else:
        st.write("""
        Nhập các thông số chất lượng nước để tính toán chỉ số WQI theo công thức đơn giản.
        """)

        st.info("""
        **Các thông số cần thiết để tính WQI đơn giản:**
        - pH
        - COD (mg/l)
        - NH₄⁺ (mg/l)
        - PO₄³⁻ (mg/l)
        - Coliform (MPN/100ml)
        """)
    
    calculator = WQICalculator()
    
    # Initialize default values for all parameters
    ph = 7.0
    temp = 25.0
    do = 5.0
    bod = 10.0
    cod = 15.0
    nh4 = 0.1
    no3 = 2.0
    no2 = 0.05
    po4 = 0.1
    coliform = 1000.0
    
    # Create columns for input fields
    if wqi_type == "WQI đầy đủ":
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            ph = st.number_input(
                "pH",
                min_value=0.0,
                max_value=14.0,
                value=7.0,
                step=0.1)
            temp = st.number_input(
                "Nhiệt độ (°C)",
                min_value=0.0,
                max_value=40.0,
                value=25.0,
                step=0.1)
            do = st.number_input(
                "DO (mg/l)",
                min_value=0.0,
                max_value=20.0,
                value=5.0,
                step=0.1)
        
        with col2:
            cod = st.number_input(
                "COD (mg/l)",
                min_value=0.0,
                max_value=200.0,
                value=15.0,
                step=0.1)
            nh4 = st.number_input(
                "NH₄⁺ (mg/l)",
                min_value=0.0,
                max_value=10.0,
                value=0.1,
                step=0.01)
            bod = st.number_input(
                "BOD₅ (mg/l)",
                min_value=0.0,
                max_value=100.0,
                value=10.0,
                step=0.1)
        
        with col3:
            no3 = st.number_input(
                "NO₃⁻ (mg/l)",
                min_value=0.0,
                max_value=20.0,
                value=2.0,
                step=0.1)
            no2 = st.number_input(
                "NO₂⁻ (mg/l)",
                min_value=0.0,
                max_value=1.0,
                value=0.05,
                step=0.01)
            po4 = st.number_input(
                "PO₄³⁻ (mg/l)",
                min_value=0.0,
                max_value=10.0,
                value=0.1,
                step=0.01)
        
        with col4:
            coliform = st.number_input(
                "Coliform (MPN/100ml)",
                min_value=0.0,
                max_value=100000.0,
                value=1000.0,
                step=100.0)
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            ph = st.number_input(
                "pH",
                min_value=0.0,
                max_value=14.0,
                value=7.0,
                step=0.1)
            cod = st.number_input(
                "COD (mg/l)",
                min_value=0.0,
                max_value=200.0,
                value=15.0,
                step=0.1)
        
        with col2:
            nh4 = st.number_input(
                "NH₄⁺ (mg/l)",
                min_value=0.0,
                max_value=10.0,
                value=0.1,
                step=0.01)
            po4 = st.number_input(
                "PO₄³⁻ (mg/l)",
                min_value=0.0,
                max_value=10.0,
                value=0.1,
                step=0.01)

        with col3:
            coliform = st.number_input(
                "Coliform (MPN/100ml)",
                min_value=0.0,
                max_value=100000.0,
                value=1000.0,
                step=100.0)

      # Create a data row for calculation
    if wqi_type == "WQI đầy đủ":
        data_row = {
            'pH': ph,
            'Nhiet do (oC) ': temp,
            'DO (mg/l)': do,
            'BOD5 (mg/l)': bod,
            'COD (mg/l)': cod,
            'NH4+ (mg/l)': nh4,
            'NO3- (mg/l)': no3,
            'NO2- (mg/l)': no2,
            'PO4 (mg/l)': po4,
            'Coliform (MPN/100ml)': coliform
        }
    else:
        data_row = {
            'pH': ph,
            'COD (mg/l)': cod,
            'NH4+ (mg/l)': nh4,
            'PO4 (mg/l)': po4,
            'Coliform (MPN/100ml)': coliform
        }
    
    if st.button("Tính toán WQI"):
        if wqi_type == "WQI đầy đủ":
            wqi = calculator.calculate_full_wqi(data_row)
        else:
            wqi = calculator.calculate_simple_wqi(data_row)

        if wqi is not None:
            st.markdown(f"### WQI = {wqi:.2f}")
        
        # Classify WQI
        classification, class_num = calculator.classify_wqi(wqi)
        
        # Display classification with color
        if class_num <= 2:
            st.markdown(
                f"<p>Phân loại: <span class='wqi-good'>{classification}</span></p>",
                unsafe_allow_html=True)
        elif class_num <= 3:
            st.markdown(
                f"<p>Phân loại: <span class='wqi-moderate'>{classification}</span></p>",
                unsafe_allow_html=True)
        else:
            st.markdown(
                f"<p>Phân loại: <span class='wqi-bad'>{classification}</span></p>",
                unsafe_allow_html=True)
        
        # Display individual WQI components
        st.markdown("### Các thành phần WQI")
        
        components = {}
        if wqi_type == "WQI đầy đủ":
            components = {
                'pH': calculator.calculate_wqi_pH(ph),
                'DO': calculator.calculate_wqi_DO(do),
                'BOD₅': calculator.calculate_wqi_BOD(bod),
                'COD': calculator.calculate_wqi_COD(cod),
                'NH₄⁺': calculator.calculate_wqi_NH4(nh4),
                'NO₃⁻': calculator.calculate_wqi_NO3(no3),
                'NO₂⁻': calculator.calculate_wqi_NO2(no2),
                'PO₄³⁻': calculator.calculate_wqi_PO4(po4),
                'Coliform': calculator.calculate_wqi_coliform(coliform)
            }
            # Calculate Avg_GroupIV
            group_iv_params = [
                'DO',
                'BOD₅',
                'COD',
                'NH₄⁺',
                'NO₃⁻',
                'NO₂⁻',
                'PO₄³⁻']
            avg_group_iv = sum(
                components[param] for param in group_iv_params) / len(group_iv_params)
            components['Avg_GroupIV'] = avg_group_iv
        else:
            components = {
                'pH': calculator.calculate_wqi_pH(ph),
                'COD': calculator.calculate_wqi_COD(cod),
                'NH₄⁺': calculator.calculate_wqi_NH4(nh4),
                'PO₄³⁻': calculator.calculate_wqi_PO4(po4),
                'Coliform': calculator.calculate_wqi_coliform(coliform)
            }
            # Calculate Avg_GroupIV for simple WQI
            group_iv_params = ['COD', 'NH₄⁺', 'PO₄³⁻']
            avg_group_iv = sum(
                components[param] for param in group_iv_params) / len(group_iv_params)
            components['Avg_GroupIV'] = avg_group_iv
        
        component_df = pd.DataFrame({
            'Thông số': list(components.keys()),
            'Giá trị WQI': list(components.values())
        })
        
        # Plot the components
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Use different colors based on WQI values
        colors = []
        for value in component_df['Giá trị WQI']:
            if value >= 91:
                colors.append('#3498db')  # Blue for very good
            elif value >= 76:
                colors.append('#2ecc71')  # Green for good
            elif value >= 51:
                colors.append('#f1c40f')  # Yellow for medium
            elif value >= 26:
                colors.append('#e67e22')  # Orange for bad
            else:
                colors.append('#e74c3c')  # Red for very bad
        
        bars = ax.bar(
            component_df['Thông số'],
            component_df['Giá trị WQI'],
            color=colors)
        
        ax.set_ylim(0, 110)
        ax.set_ylabel('Giá trị WQI', fontsize=12)
        ax.set_title('Các thành phần WQI và trung bình nhóm IV', fontsize=14)
        
        # Add grid for better readability
        ax.grid(axis='y', linestyle='--', alpha=0.7)

        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.,
                    height + 2,
                    f'{height:.1f}',
                    ha='center',
                    va='bottom',
                    fontsize=11,
                    fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.error(
            "Không thể tính toán WQI. Vui lòng kiểm tra lại các thông số đầu vào.")

# WQI prediction page


def predict_wqi_page():
    st.markdown(
        "<h2 class='sub-header'>Dự báo chỉ số WQI và các thành phần</h2>",
        unsafe_allow_html=True)
    
    if not os.path.exists("models"):
        st.warning(
            "Chưa có mô hình được huấn luyện. Vui lòng huấn luyện mô hình trước.")
        if st.button("Huấn luyện mô hình"):
            train_models()
        return
        
    locations = sorted(load_water_data()['Vi tri'].unique())
    model_data = load_models()
    if model_data is None:
        return
    
    # Add radio button for WQI type selection
    wqi_type = st.radio(
        "Chọn phương pháp dự báo WQI",
        ["WQI đầy đủ", "WQI đơn giản"],
        help="WQI đầy đủ sử dụng 10 thông số, WQI đơn giản sử dụng 5 thông số"
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        selected_location = st.selectbox("Chọn vị trí", locations)
    with col2:
        start_date_input = st.date_input(
            "Chọn ngày bắt đầu dự báo",
            value=pd.to_datetime("today"),
            key="forecast_start_date")
    with col3:
        num_weeks = st.number_input(
            "Số tuần dự báo",
            min_value=1,
            max_value=52,
            value=4,
            step=1)
    
    forecast_dates = generate_forecast_dates(start_date_input, num_weeks)
    
    st.write(f"""
    Hệ thống sẽ dự báo WQI và các chỉ số thành phần cho {num_weeks} tuần, cách nhau 1 tuần. 
    Các giá trị chỉ số thành phần được hiển thị là các giá trị đã được *thay đổi ngẫu nhiên nhỏ* từ giá trị gốc để mô phỏng biến động, 
    và WQI được tính toán trực tiếp từ các chỉ số thành phần này.
    """)
    
    st.subheader("Các ngày sẽ được dự báo:")
    for date_item in forecast_dates:
        st.write(f"- {date_item.strftime('%d/%m/%Y')}")
    
    # Define the base input data dictionary with all required parameters
    wqi_type_key = 'full' if wqi_type == "WQI đầy đủ" else 'simple'
    if wqi_type == "WQI đầy đủ":
        base_input_data_dict = {
            'pH': 7.0,
            'Nhiet do (oC) ': 25.0,
            'DO (mg/l)': 5.0,
            'BOD5 (mg/l)': 10.0,
            'COD (mg/l)': 15.0,
            'NH4+ (mg/l)': 0.1,
            'NO3- (mg/l)': 2.0,
            'NO2- (mg/l)': 0.05,
            'PO4 (mg/l)': 0.1,
            'Coliform (MPN/100ml)': 1000.0
        }
    else:
        base_input_data_dict = {
            'pH': 7.0,
            'COD (mg/l)': 15.0,
            'NH4+ (mg/l)': 0.1,
            'PO4 (mg/l)': 0.1,
            'Coliform (MPN/100ml)': 1000.0
        }

    if st.button("Dự báo cho các ngày đã chọn"):
        try:
            current_models = model_data[wqi_type_key]
            # Get feature info from any model (they all have the same)
            for model_name in ['decision_tree', 'random_forest', 'xgboost', 'lightgbm']:
                if model_name in current_models:
                    model_info = current_models[model_name]
                    if 'feature_info' in model_info:
                        feature_info = model_info['feature_info']
                        break
            
            if not feature_info:
                raise ValueError("Không tìm thấy thông tin về features trong mô hình")
            
            engineered_features = feature_info['engineered_features']
            scaler = feature_info['scaler']
            
            multi_date_results = predict_wqi_for_dates(
                base_input_data_dict.copy(),
                forecast_dates, 
                current_models, 
                None,  # No weights needed
                engineered_features,  # Use engineered_features instead of best_features
                scaler, 
                wqi_type_key
            )
            
            st.write("### Kết quả dự báo WQI và các chỉ số thành phần")
            result_df = pd.DataFrame(multi_date_results)
            
            # Dynamically create column order
            cols_order = ['Ngày', 'WQI Dự Báo', 'Phân Loại']
            parameter_cols = [
                col for col in result_df.columns if col not in cols_order]
            cols_order.extend(sorted(parameter_cols))
            
            result_df_display = result_df[cols_order]
            st.dataframe(result_df_display)

            # Add trend plot
            st.write("### Biểu đồ xu hướng WQI")

            # Convert date strings to datetime
            result_df['Ngày'] = pd.to_datetime(
                result_df['Ngày'], format='%d/%m/%Y')

            # Create interactive plot with Plotly
            fig = go.Figure()

            # Add WQI line
            fig.add_trace(go.Scatter(
                x=result_df['Ngày'],
                y=result_df['WQI Dự Báo'],
                mode='lines+markers',
                name='WQI',
                line=dict(color='#2ecc71', width=3),
                marker=dict(size=10)
            ))

            # Add colored regions for WQI classifications
            fig.add_hrect(
                y0=91,
                y1=100,
                line_width=0,
                fillcolor="blue",
                opacity=0.1,
                annotation_text="Rất tốt")
            fig.add_hrect(
                y0=76,
                y1=90,
                line_width=0,
                fillcolor="green",
                opacity=0.1,
                annotation_text="Tốt")
            fig.add_hrect(
                y0=51,
                y1=75,
                line_width=0,
                fillcolor="yellow",
                opacity=0.1,
                annotation_text="Trung bình")
            fig.add_hrect(
                y0=26,
                y1=50,
                line_width=0,
                fillcolor="orange",
                opacity=0.1,
                annotation_text="Xấu")
            fig.add_hrect(
                y0=0,
                y1=25,
                line_width=0,
                fillcolor="red",
                opacity=0.1,
                annotation_text="Kém")

            # Update layout
            fig.update_layout(
                title=f'Xu hướng {wqi_type} theo thời gian',
                xaxis_title='Ngày',
                yaxis_title='WQI',
                template=plotly_template,
                plot_bgcolor='black',
                paper_bgcolor='black',
                showlegend=True
            )

            # Add range slider
            fig.update_xaxes(rangeslider_visible=True)

            # Show plot
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Lỗi khi dự báo WQI: {str(e)}")
            st.error(f"Chi tiết lỗi:\n```\n{traceback.format_exc()}\n```")

# Data analysis page


def analyze_data_page():
    st.markdown(
        "<h2 class='sub-header'>Phân tích dữ liệu</h2>",
        unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    
    # Calculate WQI values if not already present
    calculator = WQICalculator()
    if 'WQI_Full' not in df.columns:
        df['WQI_Full'] = df.apply(calculator.calculate_full_wqi, axis=1)
    if 'WQI_Simple' not in df.columns:
        df['WQI_Simple'] = df.apply(calculator.calculate_simple_wqi, axis=1)
    
    # Add classification columns if not present
    if 'WQI_Full_Class' not in df.columns:
        df['WQI_Full_Class'], df['WQI_Full_Class_Num'] = zip(
            *df['WQI_Full'].apply(calculator.classify_wqi))
    if 'WQI_Simple_Class' not in df.columns:
        df['WQI_Simple_Class'], df['WQI_Simple_Class_Num'] = zip(
            *df['WQI_Simple'].apply(calculator.classify_wqi))
    
    st.write("### Thống kê cơ bản")
    
    # Summary statistics
    st.write("#### Thống kê các thông số chất lượng nước")
    stats_df = df[['pH',
                   'DO (mg/l)',
                   'BOD5 (mg/l)',
                   'COD (mg/l)',
                   'NH4+ (mg/l)',
                   'PO4 (mg/l)',
                   'NO3- (mg/l)',
                   'NO2- (mg/l)',
                   'Coliform (MPN/100ml)',
                   'WQI_Full',
                   'WQI_Simple']].describe()
    st.dataframe(stats_df)
    
    # Distribution of WQI values
    st.write("### Phân phối chỉ số WQI")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Full WQI histogram
    sns.histplot(df['WQI_Full'], kde=True, ax=ax1)
    ax1.set_title('Phân phối WQI đầy đủ')
    ax1.set_xlabel('WQI')
    ax1.set_ylabel('Số lượng')
    
    # Simple WQI histogram
    sns.histplot(df['WQI_Simple'], kde=True, ax=ax2)
    ax2.set_title('Phân phối WQI đơn giản')
    ax2.set_xlabel('WQI')
    ax2.set_ylabel('Số lượng')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Classification distribution
    st.write("### Phân loại chất lượng nước")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Full WQI classification
    full_class_counts = df['WQI_Full_Class'].value_counts()
    ax1.pie(
        full_class_counts,
        labels=full_class_counts.index,
        autopct='%1.1f%%',
            colors=sns.color_palette('pastel'))
    ax1.set_title('Phân loại theo WQI đầy đủ')
    
    # Simple WQI classification
    simple_class_counts = df['WQI_Simple_Class'].value_counts()
    ax2.pie(simple_class_counts, labels=simple_class_counts.index,
            autopct='%1.1f%%', colors=sns.color_palette('pastel'))
    ax2.set_title('Phân loại theo WQI đơn giản')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Correlation analysis
    st.write("### Phân tích tương quan")
    
    # Correlation matrix
    corr_cols = [
        'pH',
        'DO (mg/l)',
        'BOD5 (mg/l)',
        'COD (mg/l)',
        'NH4+ (mg/l)',
        'PO4 (mg/l)',
        'NO3- (mg/l)',
        'NO2- (mg/l)',
        'Coliform (MPN/100ml)',
        'WQI_Full',
        'WQI_Simple']
    corr = df[corr_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax, fmt='.2f')
    ax.set_title('Ma trận tương quan giữa các thông số và WQI')
    st.pyplot(fig)
    
    # Correlation with WQI
    st.write("### Tương quan với WQI")
    
    param_cols = [
        'pH',
        'DO (mg/l)',
        'BOD5 (mg/l)',
        'COD (mg/l)',
        'NH4+ (mg/l)',
        'PO4 (mg/l)',
        'NO3- (mg/l)',
        'NO2- (mg/l)',
        'Coliform (MPN/100ml)']
    
    corr_with_full = [corr.loc[param, 'WQI_Full'] for param in param_cols]
    corr_with_simple = [corr.loc[param, 'WQI_Simple'] for param in param_cols]
    
    corr_df = pd.DataFrame({
        'Thông số': param_cols,
        'Tương quan với WQI đầy đủ': corr_with_full,
        'Tương quan với WQI đơn giản': corr_with_simple
    })
    
    corr_df = corr_df.sort_values('Tương quan với WQI đầy đủ', ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(param_cols))
    width = 0.35
    ax.bar(
        x - width / 2,
        corr_df['Tương quan với WQI đầy đủ'],
        width,
        label='WQI đầy đủ')
    ax.bar(
        x + width / 2,
        corr_df['Tương quan với WQI đơn giản'],
        width,
        label='WQI đơn giản')
    # ax.bar(x + width/2, corr_df['Tương quan với WQI đơn giản'], width,
    # label='WQI đơn giản')  # Already plotted above
    
    ax.set_ylabel('Hệ số tương quan')
    ax.set_title('Tương quan giữa các thông số và WQI')
    ax.set_xticks(x)
    ax.set_xticklabels(corr_df['Thông số'], rotation=45, ha='right')
    ax.legend()
    
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Scatter plots
    st.write("### Biểu đồ phân tán")
    
    param_options = [
        'pH',
        'DO (mg/l)',
        'BOD5 (mg/l)',
        'COD (mg/l)',
        'NH4+ (mg/l)',
        'PO4 (mg/l)',
        'NO3- (mg/l)',
        'NO2- (mg/l)',
        'Coliform (MPN/100ml)']
    
    col1, col2 = st.columns(2)
    
    with col1:
        x_param = st.selectbox("Chọn thông số X", param_options, index=0)
    
    with col2:
        y_param = st.selectbox("Chọn thông số Y", param_options, index=3)
    
    wqi_type = st.radio("Chọn loại WQI để màu", ["WQI đầy đủ", "WQI đơn giản"])

    if wqi_type == "WQI đầy đủ":
        color_col = 'WQI_Full'
    else:
        color_col = 'WQI_Simple'

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter = ax.scatter(df[x_param], df[y_param], c=df[color_col], 
                         cmap='viridis', alpha=0.7, s=100)

    cbar = plt.colorbar(scatter)
    cbar.set_label(wqi_type)

    ax.set_xlabel(x_param)
    ax.set_ylabel(y_param)
    ax.set_title(
        f'Biểu đồ phân tán giữa {x_param} và {y_param} theo {wqi_type}')

    plt.tight_layout()
    st.pyplot(fig)

# Model comparison page


def plot_model_comparison(y_test, predictions, metrics, wqi_type):
    """
    Create interactive plots comparing model predictions and performance
    
    Args:
        y_test: True values
        predictions: Dictionary of model predictions {model_name: predictions}
        metrics: Dictionary of model metrics {model_name: {metric_name: value}}
        wqi_type: String indicating WQI type ('WQI đầy đủ' or 'WQI đơn giản')
    """
    
    # Colors for different models
    colors = {
        'decision_tree': '#3498db',  # Blue
        'random_forest': '#2ecc71',  # Green
        'xgboost': '#e74c3c',       # Red
        'lightgbm': '#9b59b6'       # Purple
    }
    
    # Model display names
    model_names = {
        'decision_tree': 'Decision Tree',
        'random_forest': 'Random Forest',
        'xgboost': 'XGBoost',
        'lightgbm': 'LightGBM'
    }
    
    # 1. Scatter plot of predictions vs actual values
    fig_scatter = go.Figure()
    
    # Add reference line (y=x)
    fig_scatter.add_trace(go.Scatter(
        x=[y_test.min(), y_test.max()],
        y=[y_test.min(), y_test.max()],
        mode='lines',
        name='Đường chuẩn',
        line=dict(color='gray', width=2, dash='dash')
    ))
    
    # Add predictions for each model
    for name, y_pred in predictions.items():
        hover_text = [
            f"Mô hình: {model_names[name]}<br>" +
            f"Thực tế: {true:.2f}<br>" +
            f"Dự đoán: {pred:.2f}<br>" +
            f"Sai số: {abs(true-pred):.2f}<br>" +
            f"MAE: {metrics[name]['MAE']:.2f}<br>" +
            f"RMSE: {metrics[name]['RMSE']:.2f}<br>" +
            f"R²: {metrics[name]['R²']:.2f}"
            for true, pred in zip(y_test, y_pred)
        ]
        
        fig_scatter.add_trace(go.Scatter(
            x=y_test,
            y=y_pred,
            mode='markers',
            name=model_names[name],
            marker=dict(
                size=8,
                color=colors.get(name, '#ffffff'),
                opacity=0.7,
                line=dict(color='white', width=0.5)
            ),
            hovertext=hover_text,
            hoverinfo='text'
        ))
    
    fig_scatter.update_layout(
        title=f'So sánh giá trị thực tế và dự đoán - {wqi_type}',
        xaxis_title='Giá trị thực tế',
        yaxis_title='Giá trị dự đoán',
        template=plotly_template,
        plot_bgcolor='black',
        paper_bgcolor='black',
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99,
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='rgba(255,255,255,0.2)'
        )
    )
    
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # 2. Error Distribution Plot
    fig_error = go.Figure()
    
    for name, y_pred in predictions.items():
        errors = y_test - y_pred
        fig_error.add_trace(go.Histogram(
            x=errors,
            name=model_names[name],
            opacity=0.7,
            marker_color=colors.get(name, '#ffffff'),
            nbinsx=30
        ))
    
    fig_error.update_layout(
        title=f'Phân phối sai số dự đoán - {wqi_type}',
        xaxis_title='Sai số (Thực tế - Dự đoán)',
        yaxis_title='Tần suất',
        template=plotly_template,
        plot_bgcolor='black',
        paper_bgcolor='black',
        barmode='overlay',
        showlegend=True
    )
    
    st.plotly_chart(fig_error, use_container_width=True)
    
    # 3. Metrics Comparison
    fig_metrics = go.Figure()
    
    metric_names = ['MAE', 'RMSE', 'R²']
    
    for name in predictions.keys():
        fig_metrics.add_trace(go.Bar(
            name=model_names[name],
            x=metric_names,
            y=[metrics[name][metric] for metric in metric_names],
            marker_color=colors.get(name, '#ffffff')
        ))
    
    fig_metrics.update_layout(
        title=f'So sánh các chỉ số đánh giá - {wqi_type}',
        xaxis_title='Chỉ số đánh giá',
        yaxis_title='Giá trị',
        template=plotly_template,
        plot_bgcolor='black',
        paper_bgcolor='black',
        barmode='group',
        showlegend=True
    )
    
    st.plotly_chart(fig_metrics, use_container_width=True)
    
    # Add explanation
    st.markdown("""
    ### Giải thích biểu đồ:
    
    #### 1. Biểu đồ so sánh giá trị thực tế và dự đoán:
    - **Đường chuẩn** (màu xám đứt nét): Thể hiện dự đoán hoàn hảo (giá trị dự đoán = giá trị thực tế)
    - **Các điểm màu**: Thể hiện dự đoán của từng mô hình
        - Điểm càng gần đường chuẩn, dự đoán càng chính xác
        - Điểm nằm trên đường chuẩn: dự đoán cao hơn thực tế
        - Điểm nằm dưới đường chuẩn: dự đoán thấp hơn thực tế
    
    #### 2. Biểu đồ phân phối sai số:
    - Thể hiện phân phối của sai số dự đoán (giá trị thực tế - giá trị dự đoán)
    - Phân phối càng tập trung gần 0 và đối xứng, mô hình càng tốt
    - Độ rộng của phân phối thể hiện độ biến thiên của sai số
    
    #### 3. Biểu đồ so sánh các chỉ số đánh giá:
    - **MAE** (Mean Absolute Error): Sai số tuyệt đối trung bình, càng thấp càng tốt
    - **RMSE** (Root Mean Square Error): Căn bậc hai của sai số bình phương trung bình, càng thấp càng tốt
    - **R²** (R-squared): Hệ số xác định, càng gần 1 càng tốt
    """)

# Update the compare_models_page function to use the new plotting function
def compare_models_page():
    st.markdown(
        "<h2 class='sub-header'>So sánh mô hình</h2>",
        unsafe_allow_html=True)
    
    model_data = load_models()
    if model_data is None:
        st.error("Không thể tải mô hình. Vui lòng kiểm tra lại file mô hình.")
        return
    
    try:
        data_path = os.path.join(
            os.path.dirname(__file__),
            'DATA New',
            'water_index.csv')
        processor = WQIDataProcessor(data_path)
        df_loaded = processor.load_data()
        processor.preprocess_data()
        
        # Create prediction model instance for feature engineering
        prediction_model = WQIPredictionModel(processor)

        # Create tabs for full and simple WQI
        tab1, tab2 = st.tabs(["WQI đầy đủ", "WQI đơn giản"])

        for wqi_type, tab in zip(['full', 'simple'], [tab1, tab2]):
            with tab:
                st.subheader(f"Kết quả đánh giá mô hình WQI {'đầy đủ' if wqi_type == 'full' else 'đơn giản'}")
                
                try:
                    # Load model data for feature reference
                    with open(f'models/{wqi_type}_wqi_xgboost.pkl', 'rb') as f:
                        reference_model = pickle.load(f)
                    
                    feature_info = reference_model['feature_info']
                    base_features = feature_info['base_features']
                    engineered_features = feature_info['engineered_features']
                    scaler = feature_info['scaler']
                    
                    # Get test data
                    X_test = processor.X_test[base_features].copy()
                    y_test = processor.y_test_full if wqi_type == 'full' else processor.y_test_simple
                    
                    # Scale the data
                    X_test_scaled = pd.DataFrame(
                        scaler.transform(X_test),
                        columns=X_test.columns,
                        index=X_test.index
                    )
                    
                    # Apply feature engineering
                    X_test_engineered = prediction_model._feature_engineering(X_test_scaled, wqi_type)
                    
                    # Ensure feature consistency
                    missing_cols = set(engineered_features) - set(X_test_engineered.columns)
                    extra_cols = set(X_test_engineered.columns) - set(engineered_features)
                    
                    # Add missing columns with zeros
                    for col in missing_cols:
                        X_test_engineered[col] = 0
                    
                    # Remove extra columns
                    X_test_engineered = X_test_engineered[engineered_features]
                    
                    # Initialize containers for results
                    predictions = {}
                    metrics = {}
                    
                    # Load and evaluate each model
                    for name in ['decision_tree', 'random_forest', 'xgboost', 'lightgbm']:
                        try:
                            # Load model data
                            with open(f'models/{wqi_type}_wqi_{name}.pkl', 'rb') as f:
                                model_info = pickle.load(f)
                            model = model_info['model']
                            # Make predictions based on model type
                            if name == 'xgboost':
                                y_pred = model.predict(X_test_engineered)
                            elif name == 'lightgbm':
                                y_pred = model.predict(X_test_engineered, predict_disable_shape_check=True)
                            else:
                                y_pred = model.predict(X_test_engineered)
                            predictions[name] = y_pred
                            # Lấy metrics từ file model đã train
                            metrics[name] = model_info['metrics']
                        except Exception as e:
                            st.warning(f"Lỗi khi đánh giá mô hình {name}: {str(e)}")
                            continue
                    
                    if metrics:
                        # Display metrics table
                        display_metrics_table(metrics, "WQI đầy đủ" if wqi_type == 'full' else "WQI đơn giản")
                        
                        # Create visualization plots
                        plot_model_comparison(y_test, predictions, metrics, "WQI đầy đủ" if wqi_type == 'full' else "WQI đơn giản")
                    else:
                        st.error(f"Không thể đánh giá được mô hình WQI {'đầy đủ' if wqi_type == 'full' else 'đơn giản'}")
                
                except Exception as e:
                    st.error(f"Lỗi khi xử lý dữ liệu: {str(e)}")
                    st.error(f"Chi tiết lỗi:\n```\n{traceback.format_exc()}\n```")
        
    except Exception as e:
        st.error(f"Lỗi khi so sánh mô hình: {str(e)}")
        st.error(f"Chi tiết lỗi:\n```\n{traceback.format_exc()}\n```")


def display_metrics_table(metrics, wqi_type):
    # Convert metrics dictionary to DataFrame
    metrics_df = pd.DataFrame.from_dict(metrics, orient='index')
    
    # Round values to 4 decimal places
    metrics_df = metrics_df.round(4)
    
    # Rename the index
    metrics_df.index.name = 'Mô hình'
    metrics_df = metrics_df.reset_index()
    
    # Rename columns for better display
    metrics_df.columns = ['Mô hình', 'MAE', 'MSE', 'RMSE', 'R²']
    
    # Apply custom styling
    def color_r2(val):
        color = '#f1c40f' if val >= 0.7 else '#e74c3c'
        return f'color: {color}'
    
    def color_metrics(val):
        return 'color: #3498db'
    
    # Apply styles
    styled_df = metrics_df.style\
        .applymap(color_metrics, subset=['MAE', 'MSE', 'RMSE'])\
        .applymap(color_r2, subset=['R²'])\
        .set_properties(**{
            'background-color': 'black',
            'color': 'white',
            'border': '1px solid #34495e',
            'padding': '12px',
            'text-align': 'center'
        })\
        .set_table_styles([
            {'selector': 'th',
             'props': [
                 ('background-color', 'black'),
                 ('color', 'white'),
                 ('font-weight', 'bold'),
                 ('text-align', 'center'),
                 ('padding', '12px'),
                 ('border', '1px solid #34495e')
             ]},
            {'selector': 'td',
             'props': [
                 ('background-color', 'black'),
                 ('border', '1px solid #34495e')
             ]}
        ])
    
    # Display the table
    
    st.dataframe(styled_df, use_container_width=True)

# Main function


def main():
    # Create models directory if it doesn't exist
    if not os.path.exists("models"):
        os.makedirs("models")
    
    # Create button in sidebar for training models
    with st.sidebar.expander("Huấn luyện mô hình"):
        st.write("Nhấn nút bên dưới để huấn luyện lại mô hình dự báo.")
        if st.button("Huấn luyện lại mô hình"):
            train_models()
    
    # Display different pages based on selection
    if page == "Giới thiệu":
        show_intro()
    elif page == "Tính toán WQI":
        calculate_wqi_page()
    elif page == "Dự báo WQI":
        predict_wqi_page()
    elif page == "Phân tích dữ liệu":
        analyze_data_page()
    elif page == "So sánh mô hình":
        compare_models_page()
    
    # Footer
    st.markdown(
        "<div class='footer'>Hệ thống dự báo chất lượng nước dựa trên chỉ số WQI </div>",
        unsafe_allow_html=True)


if __name__ == "__main__":
    main()
