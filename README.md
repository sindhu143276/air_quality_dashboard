# Air Quality Monitoring System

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
