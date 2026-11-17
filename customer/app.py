from pathlib import Path
import re

import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


DATASET_ID = "vjchoudhary7/customer-segmentation-tutorial-in-python"
REQUIRED_COLUMNS = {
    "Age": {"age"},
    "Annual Income (k$)": {"annualincomek", "annualincome"},
    "Spending Score (1-100)": {
        "spendingscore1100",
        "spendingscore",
    },
}
OPTIONAL_COLUMNS = {
    "CustomerID": {"customerid"},
    "Gender": {"gender"},
}


def normalize_column_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def load_customer_data(source):
    raw_data = pd.read_csv(source)
    column_lookup = {
        normalize_column_name(column): column for column in raw_data.columns
    }
    selected_columns = {}

    for target, aliases in {**REQUIRED_COLUMNS, **OPTIONAL_COLUMNS}.items():
        source_column = next(
            (column_lookup[alias] for alias in aliases if alias in column_lookup),
            None,
        )
        if source_column is not None:
            selected_columns[target] = raw_data[source_column]

    missing_columns = set(REQUIRED_COLUMNS) - set(selected_columns)
    if missing_columns:
        raise ValueError(
            "The CSV must include Age, Annual Income (k$), and "
            "Spending Score (1-100) columns."
        )

    customers = pd.DataFrame(selected_columns)
    for column in REQUIRED_COLUMNS:
        customers[column] = pd.to_numeric(customers[column], errors="coerce")
    customers = customers.dropna(subset=list(REQUIRED_COLUMNS))

    if customers.empty:
        raise ValueError("No rows with valid age, income, and spending values were found.")

    if "CustomerID" not in customers:
        customers.insert(0, "CustomerID", range(1, len(customers) + 1))
    if "Gender" not in customers:
        customers["Gender"] = "Unspecified"
    else:
        customers["Gender"] = customers["Gender"].fillna("Unspecified").astype(str)

    return customers.reset_index(drop=True)


def load_kaggle_dataset():
    try:
        import kagglehub
    except ImportError as error:
        raise ImportError(
            "KaggleHub is not installed. Install the packages in requirements.txt "
            "and try again."
        ) from error

    dataset_directory = Path(kagglehub.dataset_download(DATASET_ID))
    csv_files = sorted(dataset_directory.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("The downloaded Kaggle dataset contains no CSV file.")

    csv_path = next(
        (path for path in csv_files if path.stem.lower() == "mall_customers"),
        csv_files[0],
    )
    return load_customer_data(csv_path)


st.set_page_config(
    page_title="Mall Customer Insights",
    page_icon="M",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: #f7f8fc; }
    [data-testid="stSidebar"] { background: #111827; }
    [data-testid="stSidebar"] * { color: #f9fafb; }
    .hero {
        padding: 1.5rem 1.8rem;
        margin-bottom: 1rem;
        border-radius: 18px;
        color: white;
        background: linear-gradient(115deg, #172554, #4f46e5 70%, #7c3aed);
    }
    .hero p { margin-bottom: 0; color: #dbeafe; }
    div[data-testid="stMetric"] {
        padding: 1rem;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        background: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Mall insights")
st.sidebar.caption("Customer segmentation dashboard")


if st.sidebar.button("Download Kaggle dataset", use_container_width=True):
    try:
        st.session_state["customer_data"] = load_kaggle_dataset()
    except (ImportError, FileNotFoundError) as error:
        st.sidebar.error(str(error))
        st.stop()

customers = st.session_state.get("customer_data")
st.markdown(
    """
    <div class="hero">
        <h1>Know your shoppers.</h1>
        <p>Explore customer groups and discover who visits your mall.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if customers is None:
    st.info(
        " "
    )
    st.stop()

max_clusters = min(8, len(customers))
cluster_count = st.sidebar.selectbox(
    "Customer groups",
    options=list(range(1, max_clusters + 1)),
    index=min(4, max_clusters - 1),
)
genders = sorted(customers["Gender"].unique().tolist())
selected_genders = st.sidebar.multiselect("Gender", genders, default=genders)
age_min = int(customers["Age"].min())
age_max = int(customers["Age"].max())
if age_min == age_max:
    age_range = (age_min, age_max)
    st.sidebar.caption(f"All customers are {age_min} years old.")
else:
    age_range = st.sidebar.slider(
        "Age range",
        min_value=age_min,
        max_value=age_max,
        value=(age_min, age_max),
    )

features = customers[["Annual Income (k$)", "Spending Score (1-100)"]]
scaled_features = StandardScaler().fit_transform(features)
customers = customers.copy()
customers["Segment"] = (
    KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    .fit_predict(scaled_features)
    .astype(str)
)
customers["Segment"] = "Group " + (customers["Segment"].astype(int) + 1).astype(str)

filtered_customers = customers[
    customers["Gender"].isin(selected_genders)
    & customers["Age"].between(age_range[0], age_range[1])
]

st.subheader("Customer overview")
metric_columns = st.columns(4)
metric_columns[0].metric("Customers", f"{len(filtered_customers):,}")
metric_columns[1].metric(
    "Average age",
    f"{filtered_customers['Age'].mean():.0f}" if not filtered_customers.empty else "-",
)
metric_columns[2].metric(
    "Average income",
    f"${filtered_customers['Annual Income (k$)'].mean():.0f}k"
    if not filtered_customers.empty
    else "-",
)
metric_columns[3].metric(
    "Average spend score",
    f"{filtered_customers['Spending Score (1-100)'].mean():.0f}"
    if not filtered_customers.empty
    else "-",
)

chart_column, summary_column = st.columns([1.7, 1])
with chart_column:
    st.subheader("Income and spending")
    if filtered_customers.empty:
        st.info("No customers match the selected filters.")
    else:
        st.scatter_chart(
            filtered_customers,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="Segment",
            size="Age",
        )

with summary_column:
    st.subheader("Group sizes")
    if filtered_customers.empty:
        st.info("Adjust the filters to see group sizes.")
    else:
        group_sizes = (
            filtered_customers["Segment"]
            .value_counts()
            .sort_index()
            .rename_axis("Customer group")
            .to_frame("Customers")
        )
        st.bar_chart(group_sizes)

