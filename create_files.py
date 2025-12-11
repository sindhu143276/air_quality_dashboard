"""
Complete Air Quality Monitoring System - File Generator
Creates all necessary files with error fixes
"""

import os

# ============================================================================
# 1. STREAMLIT DASHBOARD (app.py)
# ============================================================================
streamlit_code = '''"""
Air Quality Monitoring System with ML Forecasting
Features: Real-time monitoring, 24h forecasts, Alert system with history
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Air Quality Monitor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {background-color: #f0f2f6;}
    .stAlert {border-radius: 10px;}
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'alert_history' not in st.session_state:
    st.session_state.alert_history = []

if 'last_check_time' not in st.session_state:
    st.session_state.last_check_time = datetime.now()

if 'monitoring_enabled' not in st.session_state:
    st.session_state.monitoring_enabled = False

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def classify_aqi(aqi):
    """Classify AQI and return category, color, and health message"""
    if aqi <= 50:
        return "Good", "🟢", "Minimal impact"
    elif aqi <= 100:
        return "Moderate", "🟡", "Acceptable air quality"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups", "🟠", "May cause respiratory discomfort"
    elif aqi <= 200:
        return "Unhealthy", "🔴", "Breathing difficulty, avoid outdoor activities"
    elif aqi <= 300:
        return "Very Unhealthy", "🟣", "Health warnings, serious discomfort"
    else:
        return "Hazardous", "🟤", "Emergency conditions, stay indoors"

def log_alert(alert_type, pm25_value, threshold, city, aqi_value):
    """Log alert to history"""
    category, color_icon, message = classify_aqi(aqi_value)
    
    alert_entry = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'city': city,
        'alert_type': alert_type,
        'pm25': round(pm25_value, 2),
        'threshold': threshold,
        'aqi': round(aqi_value, 0),
        'category': category,
        'status': f'{color_icon} ALERT'
    }
    
    # Add to history (most recent first)
    st.session_state.alert_history.insert(0, alert_entry)
    
    # Keep only last 100 alerts
    if len(st.session_state.alert_history) > 100:
        st.session_state.alert_history = st.session_state.alert_history[:100]

def get_air_quality_status(pm25):
    """Classify air quality based on PM2.5"""
    if pm25 <= 12:
        return "Good", "#10b981", "😊"
    elif pm25 <= 35.4:
        return "Moderate", "#f59e0b", "😐"
    elif pm25 <= 55.4:
        return "Unhealthy for Sensitive Groups", "#fb923c", "😷"
    elif pm25 <= 150.4:
        return "Unhealthy", "#ef4444", "😨"
    elif pm25 <= 250:
        return "Very Unhealthy", "#991b1b", "☠️"
    else:
        return "Hazardous", "#7f1d1d", "💀"

# ============================================================================
# CITY DATABASE
# ============================================================================
CITY_DATA = {
    'bangalore': {
        'avg_pm25': 67, 'temp_range': (18, 30), 'humidity_range': (50, 70),
        'wind_range': (2, 10), 'traffic': 75, 'industrial': 45, 'state': 'Karnataka'
    },
    'mysore': {
        'avg_pm25': 52, 'temp_range': (18, 32), 'humidity_range': (45, 75),
        'wind_range': (2, 12), 'traffic': 50, 'industrial': 35, 'state': 'Karnataka'
    },
    'mangalore': {
        'avg_pm25': 48, 'temp_range': (24, 32), 'humidity_range': (65, 85),
        'wind_range': (3, 15), 'traffic': 45, 'industrial': 50, 'state': 'Karnataka'
    },
    'delhi': {
        'avg_pm25': 153, 'temp_range': (15, 35), 'humidity_range': (40, 75),
        'wind_range': (2, 8), 'traffic': 85, 'industrial': 70, 'state': 'Delhi'
    },
    'mumbai': {
        'avg_pm25': 89, 'temp_range': (22, 33), 'humidity_range': (60, 85),
        'wind_range': (3, 12), 'traffic': 80, 'industrial': 60, 'state': 'Maharashtra'
    },
    'chennai': {
        'avg_pm25': 73, 'temp_range': (24, 35), 'humidity_range': (60, 80),
        'wind_range': (3, 15), 'traffic': 70, 'industrial': 50, 'state': 'Tamil Nadu'
    },
    'kolkata': {
        'avg_pm25': 112, 'temp_range': (18, 34), 'humidity_range': (55, 85),
        'wind_range': (2, 10), 'traffic': 75, 'industrial': 65, 'state': 'West Bengal'
    },
    'hyderabad': {
        'avg_pm25': 81, 'temp_range': (20, 35), 'humidity_range': (45, 70),
        'wind_range': (3, 12), 'traffic': 70, 'industrial': 55, 'state': 'Telangana'
    },
    'pune': {
        'avg_pm25': 76, 'temp_range': (18, 32), 'humidity_range': (45, 75),
        'wind_range': (3, 11), 'traffic': 65, 'industrial': 50, 'state': 'Maharashtra'
    }
}

def generate_training_data(city_data, n_samples=1000):
    """Generate synthetic training data"""
    np.random.seed(42)
    
    data = {
        'temperature': np.random.uniform(*city_data['temp_range'], n_samples),
        'humidity': np.random.uniform(*city_data['humidity_range'], n_samples),
        'wind_speed': np.random.uniform(*city_data['wind_range'], n_samples),
        'traffic_density': np.random.uniform(20, 100, n_samples),
        'industrial_activity': np.random.uniform(20, 90, n_samples),
        'day_of_week': np.random.randint(0, 7, n_samples),
        'hour': np.random.randint(0, 24, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    pm25 = (
        city_data['avg_pm25'] * 0.5 +
        df['temperature'] * 0.8 +
        df['humidity'] * 0.3 +
        df['traffic_density'] * 0.5 +
        df['industrial_activity'] * 0.6 +
        -df['wind_speed'] * 2.5 +
        np.where(df['hour'].between(7, 10) | df['hour'].between(17, 20), 15, 0) +
        np.where(df['day_of_week'] < 5, 10, -5) +
        np.random.normal(0, 10, n_samples)
    )
    
    df['pm25'] = np.clip(pm25, 10, 300)
    return df

@st.cache_resource
def train_ml_model(df):
    """Train Random Forest model"""
    X = df.drop('pm25', axis=1)
    y = df['pm25']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_scaled, y)
    
    return model, scaler

def get_current_conditions(city_data):
    """Get current conditions"""
    now = datetime.now()
    hour = now.hour
    day_of_week = now.weekday()
    
    if 6 <= hour <= 10 or 17 <= hour <= 21:
        traffic_multiplier = 1.3
    elif 0 <= hour <= 5:
        traffic_multiplier = 0.5
    else:
        traffic_multiplier = 1.0
    
    conditions = {
        'temperature': np.random.uniform(*city_data['temp_range']),
        'humidity': np.random.uniform(*city_data['humidity_range']),
        'wind_speed': np.random.uniform(*city_data['wind_range']),
        'traffic_density': city_data['traffic'] * traffic_multiplier,
        'industrial_activity': city_data['industrial'],
        'day_of_week': day_of_week,
        'hour': hour
    }
    
    return conditions

def generate_forecast(model, scaler, city_data, hours=24):
    """Generate hourly forecast"""
    forecast_data = []
    current_time = datetime.now()
    
    for h in range(hours):
        future_time = current_time + timedelta(hours=h)
        hour = future_time.hour
        day_of_week = future_time.weekday()
        
        if 6 <= hour <= 10 or 17 <= hour <= 21:
            traffic = city_data['traffic'] * 1.3
        else:
            traffic = city_data['traffic']
        
        conditions = pd.DataFrame({
            'temperature': [np.random.uniform(*city_data['temp_range'])],
            'humidity': [np.random.uniform(*city_data['humidity_range'])],
            'wind_speed': [np.random.uniform(*city_data['wind_range'])],
            'traffic_density': [traffic],
            'industrial_activity': [city_data['industrial']],
            'day_of_week': [day_of_week],
            'hour': [hour]
        })
        
        scaled = scaler.transform(conditions)
        prediction = model.predict(scaled)[0]
        
        forecast_data.append({
            'time': future_time.strftime('%H:%M'),
            'pm25': prediction,
            'hour': hour
        })
    
    return pd.DataFrame(forecast_data)

def check_alerts(ml_prediction, alert_threshold, selected_city):
    """Check if alerts should be triggered"""
    aqi_value = ml_prediction * 2
    
    # Check threshold
    if ml_prediction > alert_threshold:
        log_alert(
            'PM2.5 Threshold Exceeded',
            ml_prediction,
            alert_threshold,
            selected_city,
            aqi_value
        )
        return True
    
    # Check hazardous conditions
    if aqi_value >= 200:
        log_alert(
            'Hazardous Air Quality',
            ml_prediction,
            200,
            selected_city,
            aqi_value
        )
        return True
    
    return False

# ============================================================================
# MAIN APP
# ============================================================================
st.title("🌍 Air Quality Monitoring & Forecasting System")
st.markdown("Real-time monitoring with Machine Learning predictions and Alert History")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    cities = sorted(CITY_DATA.keys())
    selected_city = st.selectbox(
        "Select City", 
        cities, 
        index=0, 
        format_func=lambda x: x.title()
    )
    
    st.markdown("---")
    st.subheader("🔔 Alert Settings")
    alert_threshold = st.slider("PM2.5 Alert Threshold (μg/m³)", 0, 200, 35)
    
    email_address = st.text_input("Email (optional)", placeholder="your@email.com")
    phone_number = st.text_input("Phone (optional)", placeholder="+1234567890")
    
    if email_address or phone_number:
        st.info("📧 Alert notifications configured")
    
    st.markdown("---")
    st.subheader("🔄 Monitoring Control")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶️ Enable", use_container_width=True):
            st.session_state.monitoring_enabled = True
            st.success("Enabled!")
    
    with col2:
        if st.button("⏹️ Disable", use_container_width=True):
            st.session_state.monitoring_enabled = False
            st.info("Disabled")
    
    if st.session_state.monitoring_enabled:
        st.success("✅ Monitoring Active")
    else:
        st.warning("⏸️ Monitoring Paused")
    
    st.markdown("---")
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.rerun()

# Get city data and train model
city_data = CITY_DATA[selected_city]
city_display = selected_city.title()

with st.spinner("Training ML model..."):
    df = generate_training_data(city_data)
    model, scaler = train_ml_model(df)

# Current conditions
st.header(f"📍 Current Conditions - {city_display}")

current_conditions = get_current_conditions(city_data)
current_df = pd.DataFrame([current_conditions])
scaled_current = scaler.transform(current_df)
ml_prediction = model.predict(scaled_current)[0]

status, color, emoji = get_air_quality_status(ml_prediction)
aqi_value = ml_prediction * 2
aqi_category, aqi_icon, aqi_message = classify_aqi(aqi_value)

# Check alerts if monitoring is enabled
if st.session_state.monitoring_enabled:
    time_since_check = (datetime.now() - st.session_state.last_check_time).total_seconds()
    if time_since_check >= 30:  # Check every 30 seconds
        check_alerts(ml_prediction, alert_threshold, selected_city)
        st.session_state.last_check_time = datetime.now()

# Display metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("PM2.5 Level", f"{ml_prediction:.1f} μg/m³")
    
with col2:
    st.markdown(f"### {emoji} {status}")
    
with col3:
    st.metric("AQI", f"{aqi_value:.0f}")
    st.caption(f"{aqi_icon} {aqi_category}")
    
with col4:
    st.metric("Temperature", f"{current_conditions['temperature']:.1f}°C")

# Alert display
if ml_prediction > alert_threshold:
    st.error(f"⚠️ ALERT: PM2.5 ({ml_prediction:.1f}) exceeds threshold ({alert_threshold})!")
    st.warning(f"🏥 {aqi_message}")

# Additional metrics
col5, col6, col7 = st.columns(3)
with col5:
    st.metric("Humidity", f"{current_conditions['humidity']:.0f}%")
with col6:
    st.metric("Wind Speed", f"{current_conditions['wind_speed']:.1f} m/s")
with col7:
    st.metric("Traffic Density", f"{current_conditions['traffic_density']:.0f}/100")

st.markdown("---")

# ============================================================================
# ALERT HISTORY
# ============================================================================
st.header("📋 Alert History")

if len(st.session_state.alert_history) > 0:
    history_df = pd.DataFrame(st.session_state.alert_history)
    
    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "timestamp": "Time",
            "city": "City",
            "alert_type": "Alert Type",
            "pm25": st.column_config.NumberColumn("PM2.5", format="%.2f μg/m³"),
            "threshold": st.column_config.NumberColumn("Threshold", format="%.0f"),
            "aqi": st.column_config.NumberColumn("AQI", format="%.0f"),
            "category": "Category",
            "status": "Status"
        }
    )
    
    # Summary statistics
    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    with col_s1:
        st.metric("Total Alerts", len(history_df))
    with col_s2:
        threshold_alerts = sum(1 for a in st.session_state.alert_history 
                              if 'Threshold' in a['alert_type'])
        st.metric("Threshold Alerts", threshold_alerts)
    with col_s3:
        hazardous_alerts = sum(1 for a in st.session_state.alert_history 
                              if 'Hazardous' in a['alert_type'])
        st.metric("Hazardous Alerts", hazardous_alerts)
    with col_s4:
        st.metric("Max PM2.5", f"{history_df['pm25'].max():.1f}")
    
    # Action buttons
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        csv_data = history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download History",
            data=csv_data,
            file_name=f'alerts_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
            mime='text/csv',
            use_container_width=True
        )
    with col_b2:
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.alert_history = []
            st.rerun()
else:
    st.info("ℹ️ No alerts yet. Enable monitoring to start tracking.")

st.markdown("---")

# ============================================================================
# FORECAST
# ============================================================================
st.header("📈 24-Hour Forecast")
forecast_df = generate_forecast(model, scaler, city_data, hours=24)

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=forecast_df['time'],
    y=forecast_df['pm25'],
    mode='lines+markers',
    name='PM2.5 Forecast',
    line=dict(color='#3b82f6', width=3),
    marker=dict(size=6)
))

fig.add_hline(y=35.4, line_dash="dash", line_color="orange", 
              annotation_text="Moderate")
fig.add_hline(y=55.4, line_dash="dash", line_color="red", 
              annotation_text="Unhealthy")
fig.add_hline(y=alert_threshold, line_dash="dot", line_color="purple", 
              annotation_text="Your Threshold")

fig.update_layout(
    title="PM2.5 Forecast - Next 24 Hours",
    xaxis_title="Time",
    yaxis_title="PM2.5 (μg/m³)",
    height=400,
    hovermode='x unified'
)

st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# ANALYSIS TABS
# ============================================================================
st.markdown("---")
st.header("📊 Data Analysis")

tab1, tab2, tab3, tab4 = st.tabs([
    "Correlations", "Distribution", "Time Patterns", "AQI Guide"
])

with tab1:
    correlation_data = df.corr()['pm25'].drop('pm25').sort_values(ascending=False)
    fig_corr = px.bar(
        x=correlation_data.values,
        y=correlation_data.index,
        orientation='h',
        title='Feature Correlation with PM2.5',
        labels={'x': 'Correlation', 'y': 'Feature'}
    )
    st.plotly_chart(fig_corr, use_container_width=True)

with tab2:
    fig_dist = px.histogram(
        df, x='pm25', nbins=50, 
        title='PM2.5 Distribution',
        labels={'pm25': 'PM2.5 (μg/m³)', 'count': 'Frequency'}
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with tab3:
    hourly_avg = df.groupby('hour')['pm25'].mean().reset_index()
    fig_hourly = px.line(
        hourly_avg, x='hour', y='pm25', 
        title='Average PM2.5 by Hour of Day',
        labels={'hour': 'Hour', 'pm25': 'PM2.5 (μg/m³)'},
        markers=True
    )
    st.plotly_chart(fig_hourly, use_container_width=True)

with tab4:
    st.subheader("📖 AQI Categories & Health Guidelines")
    
    aqi_guide = pd.DataFrame({
        'AQI Range': ['0-50', '51-100', '101-150', '151-200', '201-300', '300+'],
        'Category': ['Good', 'Moderate', 'Unhealthy (Sensitive)', 
                    'Unhealthy', 'Very Unhealthy', 'Hazardous'],
        'Icon': ['🟢', '🟡', '🟠', '🔴', '🟣', '🟤'],
        'Health Impact': [
            'Minimal impact',
            'Acceptable quality',
            'Respiratory discomfort',
            'Avoid outdoor activity',
            'Serious health effects',
            'Emergency - stay indoors'
        ]
    })
    
    st.table(aqi_guide)
    
    st.markdown("""
    ### 💡 Key Information
    - **PM2.5**: Particulate matter ≤2.5 micrometers
    - **AQI**: Air Quality Index (0-500 scale)
    - **Sensitive Groups**: Children, elderly, respiratory conditions
    
    ### 🏥 Action Guidelines
    - **AQI > 100**: Limit prolonged outdoor exposure
    - **AQI > 150**: Wear N95 masks outdoors
    - **AQI > 200**: Stay indoors, use air purifiers
    - **AQI > 300**: Emergency - close windows, stay inside
    """)

# Footer
st.markdown("---")
st.markdown(f"""
### 📖 System Information
- **Cities Supported**: {len(CITY_DATA)} Indian cities
- **ML Model**: Random Forest Regressor
- **Forecast Range**: 24 hours
- **Update Frequency**: Real-time
- **Last Updated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
""")

# Download training data
csv_train = df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="📥 Download Training Data",
    data=csv_train,
    file_name=f'training_{selected_city}_{datetime.now().strftime("%Y%m%d")}.csv',
    mime='text/csv'
)
'''

# ============================================================================
# 2. REQUIREMENTS.TXT
# ============================================================================
requirements = '''streamlit==1.31.0
numpy==1.24.3
pandas==2.0.3
plotly==5.18.0
scikit-learn==1.3.2
'''

# ============================================================================
# 3. README
# ============================================================================
readme = '''# Air Quality Monitoring System

Real-time air quality monitoring with ML-powered forecasts and intelligent alerts.

## Features
- 🌍 Real-time PM2.5 monitoring for 9 Indian cities
- 🤖 24-hour ML forecasts using Random Forest
- 🔔 Smart alert system with customizable thresholds
- 📊 Comprehensive data analysis and visualizations
- 📥 Export capabilities for data and alerts

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
streamlit run app.py
```

3. Open browser at: http://localhost:8501

## Usage

### Basic Monitoring
1. Select your city from the sidebar
2. View current PM2.5 levels and AQI
3. Check 24-hour forecast

### Alert System
1. Set your PM2.5 threshold in sidebar
2. Enable monitoring
3. System checks every 30 seconds
4. View alerts in Alert History section

### Data Analysis
- Explore correlations between weather factors
- View PM2.5 distributions
- Analyze hourly patterns
- Review AQI health guidelines

## Cities Supported
- Bangalore, Mysore, Mangalore (Karnataka)
- Delhi, Mumbai, Chennai, Kolkata
- Hyderabad, Pune

## Technical Details
- **Model**: Random Forest Regressor (100 trees)
- **Features**: Temperature, humidity, wind, traffic, industrial activity
- **Forecast**: 24-hour hourly predictions
- **Alert Interval**: 30 seconds

## Notes
- Data is simulated for demonstration
- For production use, integrate real API data sources
- Email/SMS alerts require SMTP/Twilio configuration

## License
MIT License
'''

# ============================================================================
# WRITE FILES
# ============================================================================
def create_files():
    """Create all project files"""
    files = {
        'app.py': streamlit_code,
        'requirements.txt': requirements,
        'README.md': readme
    }
    
    print("Creating Air Quality Monitoring System files...")
    print("=" * 60)
    
    for filename, content in files.items():
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ Created: {filename}")
        except Exception as e:
            print(f"❌ Error creating {filename}: {e}")
    
    print("=" * 60)
    print("\n✨ Setup complete!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Run the app: streamlit run app.py")
    print("3. Open browser at: http://localhost:8501")
    print("\n📖 See README.md for full documentation")

if __name__ == "__main__":
    create_files()