import streamlit as st
import numpy as np

st.title("Tính WQI & Phân loại Chất lượng Nước")
st.markdown("""
Nhập các thông số sau để tính chỉ số chất lượng nước (WQI):

- **Temperature (°C)**
- **pH**
- **Salinity (‰)**
- **Turbidity (NTU)**
- **Chlorophyll (µg/L)**
- **DO (mg/L)**

Các công thức tính được áp dụng như sau:

1. **DO_sub_index:**  
  DO_sat = 14.652 − 0.41022×T + 0.0079910×T² − 0.000077774×T³  
  DO_sub_index = min((DO / DO_sat) × 100, 100)

2. **pH_sub_index:**  
  - Nếu 6.5 ≤ pH ≤ 8.5: 100  
  - Nếu pH < 6.5: 100 × (pH / 6.5)  
  - Nếu pH > 8.5: 100 × ((10 − pH) / (10 − 8.5))

3. **Salinity_sub_index:**  
  - Nếu Salinity ≤ 0.5 ‰: 100  
  - Nếu Salinity > 0.5 ‰: giảm tuyến tính xuống 0 khi đạt 1.0 ‰

4. **Turbidity_sub_index:**  
  - 0 NTU → 100  
  - 10 NTU → 0 (tuyến tính)

5. **Chlorophyll_sub_index:**  
  - ≤ 1 µg/L: 100  
  - ≥ 20 µg/L: 0  

6. **Temperature_sub_index:**  
  - Nếu 15 ≤ T ≤ 25°C: 100  
  - Nếu T < 15°C: 100 × (T / 15)  
  - Nếu T > 25°C: 100 × ((40 − T) / (40 − 25)) (với giả sử T = 40°C → 0)

Trọng số:
- DO: 0.20  
- pH: 0.15  
- Salinity: 0.10  
- Turbidity: 0.15  
- Chlorophyll: 0.20  
- Temperature: 0.20

WQI = 0.20×DO_sub_index + 0.15×pH_sub_index + 0.10×Salinity_sub_index + 0.15×Turbidity_sub_index + 0.20×Chlorophyll_sub_index + 0.20×Temperature_sub_index.
""")

# ------------------------------------------------
# Các hàm tính sub-index cho từng thông số:
# ------------------------------------------------
def do_sub_index(temp, do_val):
    DO_sat = 14.652 - 0.41022 * temp + 0.0079910 * (temp**2) - 0.000077774 * (temp**3)
    if DO_sat > 0:
        pct = (do_val / DO_sat) * 100
    else:
        pct = 0
    return min(pct, 100)

def pH_sub_index(pH):
    if 6.5 <= pH <= 8.5:
        return 100
    elif pH < 6.5:
        return 100 * (pH / 6.5)
    else:
        score = 100 * ((10 - pH) / (10 - 8.5))
        return max(score, 0)

def salinity_sub_index(salinity):
    threshold = 0.5
    upper_limit = 1.0
    if salinity <= threshold:
        return 100
    else:
        score = 100 * (1 - (salinity - threshold) / (upper_limit - threshold))
        return max(score, 0)

def turbidity_sub_index(turbidity):
    T_min = 0
    T_max = 10
    if turbidity <= T_min:
        return 100
    elif turbidity < T_max:
        return 100 * (1 - (turbidity - T_min) / (T_max - T_min))
    else:
        return 0

def chlorophyll_sub_index(chl):
    chl_min = 1
    chl_max = 20
    if chl <= chl_min:
        return 100
    elif chl < chl_max:
        return 100 * (1 - (chl - chl_min) / (chl_max - chl_min))
    else:
        return 0

def temperature_sub_index(temp):
    if 15 <= temp <= 25:
        return 100
    elif temp < 15:
        return 100 * (temp / 15)
    else:
        upper_bound = 40
        if temp > upper_bound:
            return 0
        else:
            return 100 * ((upper_bound - temp) / (upper_bound - 25))

# Trọng số cho từng chỉ số
weights = {
    "DO": 0.20,
    "pH": 0.15,
    "Salinity": 0.10,
    "Turbidity": 0.15,
    "Chlorophyll": 0.20,
    "Temperature": 0.20
}

def calculate_wqi(temp, pH, salinity, turbidity, chlorophyll, do_val):
    do_idx     = do_sub_index(temp, do_val)
    ph_idx     = pH_sub_index(pH)
    sal_idx    = salinity_sub_index(salinity)
    turb_idx   = turbidity_sub_index(turbidity)
    chl_idx    = chlorophyll_sub_index(chlorophyll)
    temp_idx   = temperature_sub_index(temp)
    
    wqi = (weights["DO"] * do_idx +
           weights["pH"] * ph_idx +
           weights["Salinity"] * sal_idx +
           weights["Turbidity"] * turb_idx +
           weights["Chlorophyll"] * chl_idx +
           weights["Temperature"] * temp_idx)
    return wqi

def classify_wqi(wqi):
    if wqi >= 90:
        return "Loại A1 - Sử dụng cho cấp nước sinh hoạt"
    elif 75 <= wqi < 90:
        return "Loại A2 - Sử dụng cho giao thông thủy"
    elif 60 <= wqi < 75:
        return "Loại B - Tưới tiêu"
    else:
        return "Loại C - Không đạt tiêu chuẩn"

# ------------------------------------------------
# Giao diện nhập liệu thủ công cho mẫu nước
# ------------------------------------------------
st.header("Nhập các thông số để tính WQI")

# Sử dụng st.columns để bố trí các input
col1, col2, col3 = st.columns(3)

with col1:
    temp_input = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=20.0, step=0.1)
    pH_input = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
with col2:
    salinity_input = st.number_input("Salinity (‰)", min_value=0.0, max_value=5.0, value=0.3, step=0.01)
    turbidity_input = st.number_input("Turbidity (NTU)", min_value=0.0, max_value=50.0, value=5.0, step=0.1)
with col3:
    chlorophyll_input = st.number_input("Chlorophyll (µg/L)", min_value=0.0, max_value=100.0, value=5.0, step=0.1)
    do_input = st.number_input("DO (mg/L)", min_value=0.0, max_value=20.0, value=8.0, step=0.1)

if st.button("Tính WQI"):
    computed_wqi = calculate_wqi(temp_input, pH_input, salinity_input, turbidity_input, chlorophyll_input, do_input)
    quality = classify_wqi(computed_wqi)
    
    st.subheader("Kết quả tính toán:")
    st.write(f"**WQI:** {computed_wqi:.2f}")
    st.write(f"**Phân loại:** {quality}")
