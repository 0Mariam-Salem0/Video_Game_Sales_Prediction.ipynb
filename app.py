import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "video_game_sales_model.pkl.gz"
DATA_PATH = BASE_DIR / "app_data.csv"

st.set_page_config(
    page_title="Video Game Sales Predictor Pro",
    page_icon="🎮",
    layout="wide"
)

# Inject Custom CSS for Professional Gaming UI/UX
st.markdown("""
<style>
    .main {
        background-color: #0f111a;
        color: #f0f2f6;
    }
    .stButton>button {
        background: linear-gradient(135deg, #ff007f 0%, #7f00ff 100%);
        color: white;
        border: none;
        padding: 12px 28px;
        font-weight: bold;
        border-radius: 8px;
        transition: all 0.3s ease;
        width: 100%;
        box-shadow: 0 4px 15px rgba(127, 0, 255, 0.4);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 0, 127, 0.6);
    }
    .card {
        background-color: #1e2235;
        padding: 24px;
        border-radius: 12px;
        border-left: 5px solid #7f00ff;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-container {
        background: linear-gradient(135deg, #1e2235 0%, #0f111a 100%);
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #ff007f;
        text-align: center;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Banner Image & Header
st.image("https://images.unsplash.com/photo-1538481199705-c710c4e965fc?auto=format&fit=crop&w=1200&q=80", use_container_width=True)

st.title("🎮 GameSales AI: Enterprise Video Game Predictor")
st.write("Leverage advanced machine learning to estimate global video game sales based on platform, release timeline, and structural attributes.")

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Required model or data file is missing. Please ensure your pipeline has run correctly.")
    st.stop()

@st.cache_resource
def load_model(model_path):
    import gzip
    with gzip.open(model_path, "rb") as model_file:
        return joblib.load(model_file)

@st.cache_data
def load_data(data_path):
    return pd.read_csv(data_path)

try:
    model = load_model(str(MODEL_PATH))
    data = load_data(str(DATA_PATH))
except Exception as error:
    st.error(f"Error initializing session assets: {error}")
    st.stop()

required_columns = ["Platform", "Year_of_Release", "Genre", "Publisher", "Developer", "Rating"]

tab1, tab2 = st.tabs(["🔮 Sales Prediction Engine", "📊 Interactive Market Analytics"])

with tab1:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### 🛠️ Configure Game Profile")
        with st.form("prediction_form"):
            platform = st.selectbox("Gaming Platform", sorted(data["Platform"].dropna().unique().tolist()))
            year = st.slider("Year of Release", min_value=1980, max_value=2016, value=2010)
            genre = st.selectbox("Genre", sorted(data["Genre"].dropna().unique().tolist()))

            st.markdown("**Publisher & Developer Information**")
            publisher = st.text_input("Publisher Name", value=str(data["Publisher"].mode().iloc[0]))
            developer = st.text_input("Developer Studio", value=str(data["Developer"].mode().iloc[0]))
            rating = st.selectbox("ESRB Rating", sorted(data["Rating"].dropna().unique().tolist()))

            submitted = st.form_submit_button("✨ Run Predictive Model")

    with col2:
        if submitted:
            input_data = pd.DataFrame([{
                "Platform": platform,
                "Year_of_Release": int(year),
                "Genre": genre,
                "Publisher": publisher.strip() or "Unknown",
                "Developer": developer.strip() or "Unknown",
                "Rating": rating
            }], columns=required_columns)

            try:
                prediction = float(model.predict(input_data)[0])

                st.markdown("### 📊 Estimation Results")
                st.markdown(f"""
                <div class='metric-container'>
                    <h4 style='color: #ff007f;'>PREDICTED GLOBAL SALES</h4>
                    <h1 style='font-size: 3.5rem; margin: 10px 0;'>{prediction:.2f}M <span style='font-size: 1.5rem;'>Units</span></h1>
                    <p style='color: #a0aec0;'>Estimated global market distribution based on historically registered release metrics.</p>
                </div>
                """, unsafe_allow_html=True)

                # Fun Creative Illustrations
                st.markdown("#### 🚀 Distribution Impact Profile")
                sub_c1, sub_c2, sub_c3 = st.columns(3)
                with sub_c1:
                    st.metric("Target Base Rank", "High Potential" if prediction > 1.0 else "Medium/Niche")
                with sub_c2:
                    st.metric("Equivalent Shipments", f"{int(prediction * 1000):,} Box Pallets")
                with sub_c3:
                    st.metric("Audience Reach Index", f"{(prediction * 2.5):.1f}x Multiplier")

                # Quick prediction context chart
                st.markdown("#### 📈 Platform Comparison vs Your Prediction")
                platform_avg = data[data['Platform'] == platform]['Year_of_Release'].count()
                st.info(f"Your predicted game stands against {platform_avg} other historical titles published for the {platform}.")

            except Exception as error:
                st.error(f"Model execution error: {error}")
        else:
            st.markdown("### 💡 Interactive Sandbox Guide")
            st.write("Set configuration parameters on the left and select the 'Run Predictive Model' button to compute game performance forecasts using random forest ensembles.")
            st.image("https://images.unsplash.com/photo-1550745165-9bc0b252726f?auto=format&fit=crop&w=800&q=80", use_container_width=True)

with tab2:
    st.markdown("### 📉 Historical Game Library Insights")
    st.write("Explore distribution metrics and dataset relationships from the historical records.")

    stat_col1, stat_col2 = st.columns(2)

    with stat_col1:
        st.markdown("#### Genre Distribution")
        genre_counts = data['Genre'].value_counts().reset_index()
        genre_counts.columns = ['Genre', 'Count']
        fig_genre = px.pie(
            genre_counts,
            names='Genre',
            values='Count',
            color_discrete_sequence=px.colors.sequential.RdBu,
            hole=0.4
        )
        fig_genre.update_layout(template="plotly_dark", margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_genre, use_container_width=True)

    with stat_col2:
        st.markdown("#### Volume of Releases by Year")
        year_counts = data['Year_of_Release'].value_counts().reset_index()
        year_counts.columns = ['Year', 'Count']
        year_counts = year_counts.sort_values('Year')
        fig_year = px.line(
            year_counts,
            x='Year',
            y='Count',
            markers=True,
            color_discrete_sequence=['#ff007f']
        )
        fig_year.update_layout(template="plotly_dark", margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_year, use_container_width=True)

    st.markdown("#### Platform Availability Density")
    platform_counts = data['Platform'].value_counts().reset_index()
    platform_counts.columns = ['Platform', 'Count']
    fig_platform = px.bar(
        platform_counts.head(15),
        x='Platform',
        y='Count',
        color='Count',
        color_continuous_scale='Viridis'
    )
    fig_platform.update_layout(template="plotly_dark")
    st.plotly_chart(fig_platform, use_container_width=True)

st.divider()
st.caption("Experimental ML pipeline dashboard. Under no circumstance should estimated outputs be treated as guaranteed legal or business financial benchmarks.")
