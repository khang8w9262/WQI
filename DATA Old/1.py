import streamlit as st
import pandas as pd
import numpy as np

# Giả sử bạn đã có hàm tính WQI từ các thông số đầu vào (có thể là DO, pH, Salinity, v.v.)
def calculate_wqi(do, ph, salinity):
    # Ví dụ: tính WQI từ 3 thông số với giới hạn QCVN giả định
    S_do = 6.0      # mg/L, giới hạn dưới của DO
    S_ph = 8.5      # pH, giới hạn trên (với khoảng an toàn 6.5-8.5)
    S_sal = 0.5     # ‰, giới hạn mặn

    # Tính tỷ lệ so sánh (ví dụ minh họa)
    ratio_do = do / S_do
    # Với pH, nếu dưới 6.5 ta gán bằng 0, nếu trên 8.5 gán bằng 1
    if ph < 6.5:
        ratio_ph = 0
    elif ph > 8.5:
        ratio_ph = 1
    else:
        ratio_ph = (ph - 6.5) / (8.5 - 6.5)
    ratio_sal = salinity / S_sal

    # Trọng số (giả sử) theo QĐ 1460
    w_do = 0.17
    w_ph = 0.08
    w_sal = 0.07

    # Tổng hợp (ví dụ nhân 100 để ra thang điểm 0-100)
    wqi = (w_do * ratio_do + w_ph * ratio_ph + w_sal * ratio_sal) * 100
    return wqi

def classify_wqi(wqi):
    """
    Phân loại chất lượng nước dựa trên WQI theo hình minh họa:
    - WQI >= 90: Loại A1 - Sử dụng cho cấp nước sinh hoạt
    - 75 <= WQI < 90: Loại A2 - Sử dụng cho giao thông thủy
    - 60 <= WQI < 75: Loại B - Tưới tiêu
    - WQI < 60: Loại C - Không đạt tiêu chuẩn
    """
    if wqi is None or np.isnan(wqi):
        return "Không xác định (thiếu dữ liệu)"
    elif wqi >= 90:
        return "Loại A1 - Sử dụng cho cấp nước sinh hoạt"
    elif wqi >= 75:
        return "Loại A2 - Sử dụng cho giao thông thủy"
    elif wqi >= 60:
        return "Loại B - Tưới tiêu"
    else:
        return "Loại C - Không đạt tiêu chuẩn"

# Giao diện Streamlit
st.title("Dự đoán chất lượng nước")
st.subheader("Nhập các thông số đo được")

# Nhập thông số
do = st.number_input("Dissolved Oxygen (mg/L)", min_value=0.0, max_value=20.0, value=6.0, step=0.1)
ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
salinity = st.number_input("Salinity (‰)", min_value=0.0, max_value=10.0, value=0.5, step=0.1)

# Có thể thêm các thông số khác như Specific Conductance, Turbidity, Chlorophyll, Temperature theo yêu cầu

if st.button("Tính chất lượng nước"):
    # Tính chỉ số WQI
    wqi_value = calculate_wqi(do, ph, salinity)
    classification = classify_wqi(wqi_value)
    st.write(f"Chỉ số WQI: **{wqi_value:.2f}**")
    st.write(f"Phân loại chất lượng nước: **{classification}**")
