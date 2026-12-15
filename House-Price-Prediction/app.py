
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Real Estate AI Dashboard",
    page_icon="🏡",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}

[data-testid="stSidebar"] {
    background-color: #14243a;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #17365d;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

.stButton > button {
    background-color: #17365d;
    color: white;
    border-radius: 8px;
    width: 100%;
    height: 45px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #28578a;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATASET ----------------

@st.cache_data
def load_data():
    return pd.read_csv("house_data.csv")

data = load_data()

# ---------------- TRAIN MODEL ----------------

X = data[["Area", "Bedrooms", "Bathrooms", "Age"]]
y = data["Price"]

model = LinearRegression()
model.fit(X, y)

# Evaluate model on test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

evaluation_model = LinearRegression()
evaluation_model.fit(X_train, y_train)

predictions = evaluation_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# ---------------- SIDEBAR ----------------

st.sidebar.title("🏡 Real Estate AI")
st.sidebar.caption("Intelligent Property Valuation")

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Price Prediction", "Data Analysis", "About Project"]
)

st.sidebar.divider()
st.sidebar.caption("Powered by Python & Machine Learning")

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Real Estate Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Analyze property data and estimate house values using AI.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Properties", len(data))
    col2.metric("Average Price", f"₹ {data['Price'].mean():,.0f}")
    col3.metric("Average Area", f"{data['Area'].mean():,.0f} sq ft")
    col4.metric("Average Bedrooms", f"{data['Bedrooms'].mean():.1f}")

    st.divider()

    st.subheader("📊 Property Price Overview")

    left, right = st.columns(2)

    with left:
        st.write("**House Area vs Price**")
        st.scatter_chart(
            data,
            x="Area",
            y="Price"
        )

    with right:
        st.write("**Price Distribution**")
        st.bar_chart(
            data,
            x="Bedrooms",
            y="Price"
        )

    st.subheader("🏘️ Property Dataset")
    st.dataframe(data, use_container_width=True)

# ---------------- PRICE PREDICTION ----------------

elif page == "Price Prediction":

    st.markdown(
        '<div class="main-title">AI Property Price Predictor</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter property information to estimate its price.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.subheader("🏠 Property Information")

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input(
            "Area (Square Feet)",
            min_value=100,
            max_value=10000,
            value=1500,
            step=100
        )

        bedrooms = st.number_input(
            "Number of Bedrooms",
            min_value=1,
            max_value=20,
            value=3
        )

    with col2:
        bathrooms = st.number_input(
            "Number of Bathrooms",
            min_value=1,
            max_value=20,
            value=2
        )

        age = st.number_input(
            "Property Age (Years)",
            min_value=0,
            max_value=100,
            value=5
        )

    st.write("")

    if st.button("✨ Predict Property Price"):

        new_house = pd.DataFrame(
            [[area, bedrooms, bathrooms, age]],
            columns=["Area", "Bedrooms", "Bathrooms", "Age"]
        )

        predicted_price = model.predict(new_house)[0]

        st.success("Prediction completed successfully!")

        st.metric(
            "Estimated Property Price",
            f"₹ {predicted_price:,.2f}"
        )

        st.caption(
            "This is an educational estimate based on the supplied sample dataset."
        )

# ---------------- DATA ANALYSIS ----------------

elif page == "Data Analysis":

    st.markdown(
        '<div class="main-title">Property Data Analysis</div>',
        unsafe_allow_html=True
    )

    st.write("Explore the relationship between property features and prices.")

    st.subheader("Area vs House Price")
    st.scatter_chart(data, x="Area", y="Price")

    st.subheader("Bedrooms vs House Price")
    st.bar_chart(data, x="Bedrooms", y="Price")

    st.subheader("Bathrooms vs House Price")
    st.bar_chart(data, x="Bathrooms", y="Price")

    st.subheader("Dataset Statistics")
    st.dataframe(data.describe(), use_container_width=True)

# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About This Project</div>',
        unsafe_allow_html=True
    )

    st.write("""
    This project uses Machine Learning to estimate house prices
    based on property characteristics.

    **Machine Learning Algorithm:** Linear Regression

    **Input Features:**
    - Area
    - Bedrooms
    - Bathrooms
    - Property Age

    **Target:** House Price
    """)

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    col1.metric("R² Score", f"{r2:.2f}")
    col2.metric("Mean Absolute Error", f"₹ {mae:,.2f}")

    st.info(
        "The model is evaluated on a held-out test set. "
        "The dataset contains only 15 sample records, so these "
        "metrics should not be treated as real-world accuracy."
    )

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Matplotlib
    - Streamlit
    """)

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Real Estate AI | House Price Prediction | Built with Python and Streamlit"
)


