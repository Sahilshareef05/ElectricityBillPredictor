import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Power Predicter",
    page_icon="⚡",
    layout="wide"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #ffffff; }

    section[data-testid="stSidebar"] {
        background-color: #1a1d27;
        border-right: 1px solid #2e3250;
    }

    .metric-card {
        background: linear-gradient(135deg, #1a1d27, #2e3250);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #3d4270;
        text-align: center;
    }
    .metric-value { font-size: 26px; font-weight: 700; color: #4f8ef7; }
    .metric-label { font-size: 13px; color: #8888aa; margin-top: 4px; }

    .result-box {
        background: linear-gradient(135deg, #1a3a5c, #0f2540);
        border-radius: 16px;
        padding: 30px;
        border: 2px solid #4f8ef7;
        text-align: center;
        margin-top: 20px;
    }
    .result-amount { font-size: 52px; font-weight: 800; color: #4f8ef7; }
    .result-label  { font-size: 15px; color: #8888aa; margin-bottom: 8px; }

    .tip-card {
        background-color: #1a1d27;
        border-radius: 10px;
        padding: 14px 18px;
        border-left: 4px solid #4f8ef7;
        margin-bottom: 10px;
        font-size: 14px;
        color: #ccccdd;
        box-shadow: 0 1px 4px rgba(0,0,0,0.2);
    }
    .tip-card.warning { border-left-color: #f7a24f; background: #1e1a14; }
    .tip-card.success { border-left-color: #4ff7a2; background: #141e1a; }

    .usage-card {
        background: #1a1d27;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #2e3250;
        text-align: center;
        cursor: pointer;
        margin-bottom: 8px;
    }

    .section-header {
        font-size: 17px; font-weight: 700; color: #ffffff;
        margin-bottom: 14px; padding-bottom: 8px;
        border-bottom: 2px solid #4f8ef7;
    }

    .info-badge {
        background: #1a1d27;
        border: 1px solid #2e3250;
        border-radius: 8px;
        padding: 8px 14px;
        font-size: 13px;
        color: #8888aa;
        display: inline-block;
        margin-bottom: 6px;
    }

    label { color: #ccccdd !important; font-size: 13px !important; }

    .stButton > button {
        background: linear-gradient(135deg, #4f8ef7, #2563eb);
        color: white; border: none; border-radius: 10px;
        padding: 12px 0; font-size: 16px; font-weight: 700;
        width: 100%; cursor: pointer;
        box-shadow: 0 4px 12px rgba(79,142,247,0.3);
    }
    .stButton > button:hover { opacity: 0.85; }
    .stRadio label { color: #ccccdd !important; }
    .stSlider label { color: #ccccdd !important; }

    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load Model & Lookups ─────────────────────────────────────
@st.cache_resource
def load_assets():
    base = r"C:\Users\sahil\Desktop\Powerpredicter\model"
    with open(f"{base}\\rf_model.pkl",      'rb') as f: model        = pickle.load(f)
    with open(f"{base}\\model_columns.pkl", 'rb') as f: columns      = pickle.load(f)
    with open(f"{base}\\city_tariff.pkl",   'rb') as f: city_tariff  = pickle.load(f)
    with open(f"{base}\\season_hours.pkl",  'rb') as f: season_hours = pickle.load(f)
    with open(f"{base}\\month_hours.pkl",   'rb') as f: month_hours  = pickle.load(f)
    return model, columns, city_tariff, season_hours, month_hours

model, model_columns, city_tariff, season_hours, month_hours = load_assets()

# ── Load Data ────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv(
        r"C:\Users\sahil\Desktop\Powerpredicter\data\data_with_season.csv"
    )

df = load_data()

# ── Constants ────────────────────────────────────────────────
MONTHS       = ['January','February','March','April','May','June',
                'July','August','September','October','November','December']
MONTHS_SHORT = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']

CITY_LIST = sorted([
    'Hyderabad','Mumbai','New Delhi','Ahmedabad',
    'Noida','Nagpur','Shimla','Vadodara','Ratnagiri','Dahej'
])

# Usage level → actual hours mapping
USAGE_LEVELS = {
    "🌙 Low  (home mostly empty, minimal usage)":    200,
    "🏠 Medium  (normal family usage)":              400,
    "🔥 High  (AC all day, work from home)":         600,
    "⚡ Very High  (large family, heavy appliances)": 750,
}

# ── Helpers ──────────────────────────────────────────────────
def get_season(month):
    if month in [3, 4, 5]:      return 'Summer'
    elif month in [6, 7, 8, 9]: return 'Monsoon'
    elif month in [10, 11]:     return 'Post_Monsoon'
    else:                       return 'Winter'

def predict_bill(fan, refrigerator, ac, tv, monitor,
                 motorpump, month, city, monthly_hours):

    season     = get_season(month)
    city_tar   = city_tariff.get(city, 8.4)
    season_hrs = season_hours.get(season, 400)
    month_hrs  = month_hours.get(month, 400)
    total_app  = fan + refrigerator + ac + tv + monitor + motorpump

    weighted_load = (fan * 0.07 + refrigerator * 0.15 +
                     ac * 1.50 + tv * 0.10 +
                     monitor * 0.08 + motorpump * 0.75)

    summer_month = 1 if month in [3, 4, 5] else 0
    winter_month = 1 if month in [12, 1, 2] else 0
    high_ac      = 1 if ac >= 2 else 0
    peak_season  = 1 if (summer_month == 1 and high_ac == 1) else 0

    input_data = pd.DataFrame([{
        'Fan': fan, 'Refrigerator': refrigerator,
        'AirConditioner': ac, 'Television': tv,
        'Monitor': monitor, 'MotorPump': motorpump,
        'MonthlyHours': monthly_hours,
        'TariffRate': city_tar,
        'CityTariff': city_tar,
        'SeasonHours': season_hrs,
        'MonthAvgHours': month_hrs,
        'TotalAppliances': total_app,
        'WeightedLoad': weighted_load,
        'SummerMonth': summer_month,
        'WinterMonth': winter_month,
        'HighACUsage': high_ac,
        'PeakSeason': peak_season,
    }])

    for m in range(1, 13):
        input_data[f'Month_{m}'] = 1 if m == month else 0

    for col in model_columns:
        if col not in input_data.columns:
            input_data[col] = 0

    input_data = input_data[model_columns]
    return model.predict(input_data)[0]

def style_ax(fig, ax):
    fig.patch.set_facecolor('#1a1d27')
    ax.set_facecolor('#1a1d27')
    ax.tick_params(colors='#ccccdd')
    ax.set_xlabel(ax.get_xlabel(), color='#8888aa')
    ax.set_ylabel(ax.get_ylabel(), color='#8888aa')
    for spine in ax.spines.values():
        spine.set_edgecolor('#2e3250')

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Power Predicter")
    st.markdown("*Indian Household Electricity Prediction*")
    st.divider()
    page = st.radio("Navigate", [
        "🏠 Predict Bill",
        "📊 Data Insights",
        "💡 Bill Tips",
        "🔮 Next Month Forecast"
    ])
    st.divider()
    st.markdown("### 🏙️ City Tariff Rates")
    for c, rate in sorted(city_tariff.items()):
        st.markdown(f"<small>**{c}** — ₹{rate:.2f}/unit</small>",
                    unsafe_allow_html=True)
    st.divider()
    st.caption("Trained on 45,345 Indian household records")

# ════════════════════════════════════════════════════════════
# PAGE 1 — PREDICT BILL
# ════════════════════════════════════════════════════════════
if page == "🏠 Predict Bill":
    st.markdown("# ⚡ Electricity Bill Predictor")
    st.markdown("Fill in your details below to get your predicted monthly bill.")
    st.divider()

    # Stats row
    col1, col2, col3, col4 = st.columns(4)
    for c, val, label in zip(
        [col1, col2, col3, col4],
        ["45,345", "98.55%", "16", "3"],
        ["Records Trained On", "Model Accuracy", "Indian Cities", "ML Models"]
    ):
        with c:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>{val}</div>
                <div class='metric-label'>{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Location & Time ──────────────────────────────────────
    st.markdown("<div class='section-header'>📍 Location & Time</div>",
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        city = st.selectbox("🏙️ City", CITY_LIST)
    with col2:
        month = st.selectbox("📅 Month", list(range(1, 13)),
                             format_func=lambda x: MONTHS[x - 1])

    season      = get_season(month)
    auto_tariff = city_tariff.get(city, 8.4)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""<div class='info-badge'>
            🌡️ Season: <strong style='color:#4f8ef7'>{season}</strong>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='info-badge'>
            💰 Tariff: <strong style='color:#4f8ef7'>
            ₹{auto_tariff:.2f}/unit</strong> (auto for {city})
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Usage Level (friendly slider) ───────────────────────
    st.markdown("<div class='section-header'>⏱️ How Much Do You Use Electricity?</div>",
                unsafe_allow_html=True)
    st.markdown("<small style='color:#8888aa'>This replaces manual hour entry — "
                "just pick what best describes your household</small>",
                unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    usage_choice = st.radio(
        "Usage Level",
        list(USAGE_LEVELS.keys()),
        index=1,
        label_visibility="collapsed"
    )
    monthly_hours = USAGE_LEVELS[usage_choice]

    st.markdown(f"""<div class='info-badge'>
        ⏱️ Estimated hours: <strong style='color:#4f8ef7'>
        {monthly_hours} hrs/month</strong>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Appliances ───────────────────────────────────────────
    st.markdown("<div class='section-header'>🏠 Your Appliances</div>",
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        fan          = st.number_input("🌀 Fans",             1, 23, 5)
        refrigerator = st.number_input("🧊 Refrigerators",    1,  5, 1)
    with col2:
        ac           = st.number_input("❄️ Air Conditioners",  0, 10, 1)
        tv           = st.number_input("📺 Televisions",       1, 10, 2)
    with col3:
        monitor      = st.number_input("🖥️ Monitors",          0, 10, 1)
        motorpump    = st.number_input("💧 Motor Pumps",        0,  5, 0)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("⚡ Predict My Electricity Bill"):
        prediction  = predict_bill(fan, refrigerator, ac, tv,
                                   monitor, motorpump, month,
                                   city, monthly_hours)
        city_avg    = df[df['City'] == city]['ElectricityBill'].mean()
        overall_avg = df['ElectricityBill'].mean()
        diff_city    = prediction - city_avg
        diff_overall = prediction - overall_avg

        # Result box
        st.markdown(f"""
        <div class='result-box'>
            <div class='result-label'>Predicted Monthly Electricity Bill</div>
            <div class='result-amount'>₹ {prediction:,.2f}</div>
            <div class='result-label' style='margin-top:10px'>
                {city} &nbsp;|&nbsp; {MONTHS[month-1]}
                &nbsp;|&nbsp; {season}
                &nbsp;|&nbsp; Tariff ₹{auto_tariff:.2f}/unit
                &nbsp;|&nbsp; {monthly_hours} hrs/month
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Comparison
        st.markdown("<div class='section-header'>📊 How Does Your Bill Compare?</div>",
                    unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>₹{prediction:,.0f}</div>
                <div class='metric-label'>Your Predicted Bill</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            color = "#f76e6e" if diff_city > 0 else "#4ff7a2"
            arrow = "▲" if diff_city > 0 else "▼"
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>₹{city_avg:,.0f}</div>
                <div class='metric-label'>{city} Average</div>
                <div style='color:{color}; font-size:13px; margin-top:6px'>
                    {arrow} ₹{abs(diff_city):,.0f} vs you
                </div>
            </div>""", unsafe_allow_html=True)
        with col3:
            color = "#f76e6e" if diff_overall > 0 else "#4ff7a2"
            arrow = "▲" if diff_overall > 0 else "▼"
            st.markdown(f"""<div class='metric-card'>
                <div class='metric-value'>₹{overall_avg:,.0f}</div>
                <div class='metric-label'>National Average</div>
                <div style='color:{color}; font-size:13px; margin-top:6px'>
                    {arrow} ₹{abs(diff_overall):,.0f} vs you
                </div>
            </div>""", unsafe_allow_html=True)

        # Comparison chart
        fig, ax = plt.subplots(figsize=(7, 3))
        style_ax(fig, ax)
        labels = ['Your Bill', f'{city} Avg', 'National Avg']
        values = [prediction, city_avg, overall_avg]
        colors = ['#4f8ef7', '#7b6ef7', '#6ef7c4']
        bars   = ax.bar(labels, values, color=colors, edgecolor='none', width=0.4)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 20,
                    f'₹{val:,.0f}', ha='center', va='bottom',
                    color='#ccccdd', fontsize=11, fontweight='bold')
        ax.set_ylabel('Bill (₹)', color='#8888aa')
        ax.set_ylim(0, max(values) * 1.25)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Smart tips
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>💡 Smart Tips for Your Household</div>",
                    unsafe_allow_html=True)

        if ac > 2:
            st.markdown(f"""<div class='tip-card warning'>
                ⚠️ You have {ac} ACs — setting them to 24°C instead of 18°C
                saves up to 6% electricity per degree.
            </div>""", unsafe_allow_html=True)
        if fan > 10:
            st.markdown(f"""<div class='tip-card warning'>
                ⚠️ {fan} fans is quite high — switch off fans in empty rooms.
            </div>""", unsafe_allow_html=True)
        if season == 'Summer' and ac == 0:
            st.markdown("""<div class='tip-card'>
                📌 It's Summer — if you're using coolers instead of ACs,
                they use significantly less electricity.
            </div>""", unsafe_allow_html=True)
        if monthly_hours >= 600:
            st.markdown(f"""<div class='tip-card warning'>
                ⚠️ Your usage is very high ({monthly_hours} hrs/month).
                Try reducing usage during peak hours (6PM–10PM).
            </div>""", unsafe_allow_html=True)
        if prediction > overall_avg:
            st.markdown(f"""<div class='tip-card warning'>
                ⚠️ Your bill is ₹{diff_overall:,.0f} above the national average.
                Consider an energy audit to find your biggest consumer.
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class='tip-card success'>
                ✅ Your bill is ₹{abs(diff_overall):,.0f} below the national
                average. Great energy management!
            </div>""", unsafe_allow_html=True)
        if motorpump > 0:
            st.markdown(f"""<div class='tip-card warning'>
                ⚠️ You have {motorpump} motor pump(s) — run them before 6AM
                or after 10PM to avoid peak tariff hours.
            </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# PAGE 2 — DATA INSIGHTS
# ════════════════════════════════════════════════════════════
elif page == "📊 Data Insights":
    st.markdown("# 📊 Data Insights")
    st.markdown("Explore real patterns from 45,345 Indian household electricity records.")
    st.divider()

    st.markdown("<div class='section-header'>🏙️ Average Bill by City</div>",
                unsafe_allow_html=True)
    city_avg = df.groupby('City')['ElectricityBill'].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    style_ax(fig, ax)
    ax.bar(city_avg.index, city_avg.values, color='#4f8ef7', edgecolor='none')
    ax.set_ylabel('Average Bill (₹)', color='#8888aa')
    plt.xticks(rotation=45, ha='right', color='#ccccdd')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>📅 Monthly Trend</div>",
                    unsafe_allow_html=True)
        monthly = df.groupby('Month')['ElectricityBill'].mean()
        fig, ax = plt.subplots(figsize=(6, 4))
        style_ax(fig, ax)
        ax.plot(monthly.index, monthly.values,
                color='#4f8ef7', linewidth=2.5, marker='o', markersize=6)
        ax.fill_between(monthly.index, monthly.values,
                        alpha=0.15, color='#4f8ef7')
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'],
                           color='#ccccdd')
        ax.set_ylabel('Avg Bill (₹)', color='#8888aa')
        ax.grid(alpha=0.1, color='#ffffff')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("<div class='section-header'>🌡️ Bill by Season</div>",
                    unsafe_allow_html=True)
        season_avg = df.groupby('Season')['ElectricityBill'].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        style_ax(fig, ax)
        ax.bar(season_avg.index, season_avg.values,
               color=['#4f8ef7','#7b6ef7','#f76e6e','#6ef7c4'][:len(season_avg)],
               edgecolor='none')
        ax.set_ylabel('Avg Bill (₹)', color='#8888aa')
        ax.tick_params(colors='#ccccdd')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>🔌 Which Appliance Affects Bill Most?</div>",
                unsafe_allow_html=True)
    appliances   = ['Fan','Refrigerator','AirConditioner',
                    'Television','Monitor','MotorPump']
    correlations = df[appliances].corrwith(
                    df['ElectricityBill']).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 3))
    style_ax(fig, ax)
    ax.bar(correlations.index, correlations.values,
           color='#f76e6e', edgecolor='none')
    ax.set_ylabel('Correlation with Bill', color='#8888aa')
    ax.tick_params(colors='#ccccdd')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════
# PAGE 3 — BILL TIPS
# ════════════════════════════════════════════════════════════
elif page == "💡 Bill Tips":
    st.markdown("# 💡 How to Reduce Your Electricity Bill")
    st.markdown("Practical tips based on real Indian household consumption patterns.")
    st.divider()

    tips = [
        ("❄️ Air Conditioner", "warning",
         "Set your AC to 24°C instead of 18°C. Every degree increase saves up to 6% electricity. Use sleep mode at night."),
        ("🌀 Fans", "tip",
         "Switch off fans in empty rooms. Using a ceiling fan with AC lets you raise AC temperature by 4°C, saving significant power."),
        ("🧊 Refrigerator", "tip",
         "Keep your fridge away from walls and sunlight. Don't put hot food directly in. Clean coils every 6 months."),
        ("📺 Television", "tip",
         "Use the sleep timer. Avoid standby mode — it still consumes power even when the screen is off."),
        ("🖥️ Monitor", "warning",
         "Enable power saving mode. A monitor left on overnight wastes as much power as printing 800 pages."),
        ("💧 Motor Pump", "warning",
         "Run motor pumps before 6AM or after 10PM to avoid peak tariff hours. One of the biggest consumers in Indian homes."),
        ("⏱️ Peak Hours", "tip",
         "Shift heavy usage like washing machines and irons to morning hours — electricity costs more during 6PM–10PM."),
        ("💡 Lighting", "success",
         "Switch to LED bulbs. They use 75% less energy than traditional bulbs and last 25x longer."),
        ("🔌 Standby Power", "success",
         "Unplug chargers and appliances when not in use. Standby power accounts for up to 10% of your total bill."),
        ("📊 Track Monthly", "success",
         "Use the Predict page every month. If your bill goes up, check which appliance count changed."),
    ]

    col1, col2 = st.columns(2)
    for i, (title, style, text) in enumerate(tips):
        with (col1 if i % 2 == 0 else col2):
            st.markdown(f"""<div class='tip-card {style}'>
                <strong>{title}</strong><br><br>{text}
            </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# PAGE 4 — NEXT MONTH FORECAST
# ════════════════════════════════════════════════════════════
elif page == "🔮 Next Month Forecast":
    st.markdown("# 🔮 Next Month Bill Forecast")
    st.markdown("Enter your details and we'll forecast your bill for the next 3 months.")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        city_f  = st.selectbox("🏙️ City", CITY_LIST, key="fc")
        month_f = st.selectbox("📅 Current Month", list(range(1, 13)),
                               format_func=lambda x: MONTHS[x - 1], key="fm")
    with col2:
        season_f      = get_season(month_f)
        auto_tariff_f = city_tariff.get(city_f, 8.4)
        st.markdown(f"""<div class='info-badge' style='margin-top:28px'>
            🌡️ Season: <strong style='color:#4f8ef7'>{season_f}</strong>
            &nbsp;|&nbsp;
            💰 Tariff: <strong style='color:#4f8ef7'>
            ₹{auto_tariff_f:.2f}/unit</strong>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>⏱️ How Much Do You Use Electricity?</div>",
                unsafe_allow_html=True)

    usage_choice_f = st.radio(
        "Usage Level",
        list(USAGE_LEVELS.keys()),
        index=1,
        label_visibility="collapsed",
        key="fu"
    )
    monthly_hours_f = USAGE_LEVELS[usage_choice_f]

    st.markdown(f"""<div class='info-badge'>
        ⏱️ Estimated hours: <strong style='color:#4f8ef7'>
        {monthly_hours_f} hrs/month</strong>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>🏠 Your Appliances</div>",
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        fan_f          = st.number_input("🌀 Fans",             1, 23, 5,  key="ff")
        refrigerator_f = st.number_input("🧊 Refrigerators",    1,  5, 1,  key="fr")
    with col2:
        ac_f           = st.number_input("❄️ Air Conditioners",  0, 10, 1,  key="fa")
        tv_f           = st.number_input("📺 Televisions",       1, 10, 2,  key="ft")
    with col3:
        monitor_f      = st.number_input("🖥️ Monitors",          0, 10, 1,  key="fmo")
        motorpump_f    = st.number_input("💧 Motor Pumps",        0,  5, 0,  key="fmp")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔮 Forecast My Next 3 Months"):
        forecast_months = [(month_f + i - 1) % 12 + 1 for i in range(4)]
        bills = [predict_bill(fan_f, refrigerator_f, ac_f, tv_f,
                              monitor_f, motorpump_f, m,
                              city_f, monthly_hours_f)
                 for m in forecast_months]
        month_labels  = [MONTHS_SHORT[m - 1] for m in forecast_months]
        season_labels = [get_season(m) for m in forecast_months]

        st.markdown("<div class='section-header'>📅 Your Bill Forecast</div>",
                    unsafe_allow_html=True)

        cols   = st.columns(4)
        icons  = ["📍","🔮","🔮","🔮"]
        labels = ["This Month","Next Month","Month +2","Month +3"]
        colors = ["#4f8ef7","#7b6ef7","#f7a24f","#6ef7c4"]

        for i, (col, bill, label, icon, mname, seas) in enumerate(
                zip(cols, bills, labels, icons, month_labels, season_labels)):
            with col:
                st.markdown(f"""<div class='metric-card'>
                    <div style='font-size:22px'>{icon}</div>
                    <div class='metric-value' style='color:{colors[i]}'>
                        ₹{bill:,.0f}
                    </div>
                    <div class='metric-label'>{label}</div>
                    <div style='color:#8888aa; font-size:12px'>
                        {mname} · {seas}
                    </div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(9, 4))
        style_ax(fig, ax)
        bar_colors = ['#4f8ef7','#7b6ef7','#f7a24f','#6ef7c4']
        bars = ax.bar(month_labels, bills, color=bar_colors,
                      edgecolor='none', width=0.4)
        for bar, val in zip(bars, bills):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 20,
                    f'₹{val:,.0f}', ha='center', va='bottom',
                    color='#ccccdd', fontsize=11, fontweight='bold')
        ax.set_ylabel('Predicted Bill (₹)', color='#8888aa')
        ax.set_ylim(0, max(bills) * 1.25)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        trend = bills[-1] - bills[0]
        if trend > 100:
            st.markdown(f"""<div class='tip-card warning'>
                ⚠️ Your bill is expected to increase by ₹{trend:,.0f} over
                the next 3 months. Consider reducing AC and fan usage.
            </div>""", unsafe_allow_html=True)
        elif trend < -100:
            st.markdown(f"""<div class='tip-card success'>
                ✅ Good news! Your bill is expected to drop by ₹{abs(trend):,.0f}
                over the next 3 months as the season becomes milder.
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class='tip-card'>
                📌 Your bill is expected to stay fairly stable
                over the next 3 months.
            </div>""", unsafe_allow_html=True)