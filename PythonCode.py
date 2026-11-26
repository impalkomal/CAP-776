"""
Airlines Flights Data — Complete Exploratory Data Analysis & Visualisation Pipeline
Minor Project II | Master of Computer Applications (MCA)
Student: Komal Pla (Reg. No.: 12624290)
University: Lovely Professional University, School of Computer Application
Project Guide: Anirban Das
Dataset: Airlines Flights Data (Kaggle - rohitgrewal/airlines-flights-data)
"""

from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Global styling for consistent, publication-ready charts
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
})

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Dataset" / "airlines_flights_data.csv"
OUTPUT_DIR = BASE_DIR / "Output"
GRAPHS_DIR = OUTPUT_DIR / "Graphs"
TABLES_DIR = OUTPUT_DIR / "Tables"
REPORTS_DIR = OUTPUT_DIR / "Reports"
DASHBOARD_DIR = OUTPUT_DIR / "Dashboard"


def create_output_directories() -> None:
    """Create all required output directories if they do not exist."""
    for directory in [GRAPHS_DIR, TABLES_DIR, REPORTS_DIR, DASHBOARD_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    print("[INFO] Output directories verified/created.")


def load_dataset(filepath: Path) -> pd.DataFrame:
    """Load the raw CSV dataset with error handling."""
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns.")
    return df


def inspect_dataset(df: pd.DataFrame) -> str:
    """Inspect schema, dimensions, types, sample rows, and save overview report."""
    lines = []
    lines.append("=" * 72)
    lines.append("AIRLINES FLIGHTS DATA — INITIAL DATASET OVERVIEW")
    lines.append("=" * 72)
    lines.append(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    lines.append(f"Memory Usage: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
    lines.append("\nColumns and Data Types:")
    for col, dtype in df.dtypes.items():
        lines.append(f"  - {col:<20} : {dtype} (Unique: {df[col].nunique():,})")
    lines.append("\nFirst 5 Rows:")
    lines.append(df.head().to_string())
    lines.append("\nLast 5 Rows:")
    lines.append(df.tail().to_string())
    overview_text = "\n".join(lines)

    overview_path = REPORTS_DIR / "dataset_overview.txt"
    overview_path.write_text(overview_text, encoding="utf-8")
    print(f"[INFO] Saved dataset overview to {overview_path}")
    return overview_text


def analyse_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate missing value counts and percentages per column."""
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df)) * 100
    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Data_Type": df.dtypes.astype(str).values,
        "Missing_Count": missing_count.values,
        "Missing_Percentage": np.round(missing_pct.values, 4),
    })
    out_path = TABLES_DIR / "missing_values.csv"
    missing_df.to_csv(out_path, index=False)
    print(f"[INFO] Missing values analysed (Total missing: {int(missing_count.sum())}).")
    return missing_df


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Execute the complete preprocessing pipeline:
    1. Drop redundant 'index' column if present.
    2. Strip whitespace from string columns.
    3. Impute missing values (median for numeric, mode for categorical) if any exist.
    4. Detect and remove exact duplicate records (excluding original index).
    5. Validate numeric ranges (duration > 0, days_left >= 1, price > 0).
    6. Flag IQR outliers in price and duration (retained for analysis, documented).
    7. Export cleaned dataset and before/after cleaning summary.
    """
    raw_rows, raw_cols = df.shape
    raw_missing = int(df.isnull().sum().sum())

    cleaned = df.copy()

    # 1. Drop redundant index column
    dropped_cols = []
    if "index" in cleaned.columns:
        cleaned = cleaned.drop(columns=["index"])
        dropped_cols.append("index")

    # 2. Strip whitespace from object columns
    cat_cols = cleaned.select_dtypes(include="object").columns.tolist()
    for col in cat_cols:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # 3. Missing value imputation (if any)
    num_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    for col in cat_cols:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])

    # 4. Duplicate check & removal
    exact_dups = int(cleaned.duplicated().sum())
    if exact_dups > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 5. Domain validity checks
    invalid_price = int((cleaned["price"] <= 0).sum())
    invalid_duration = int((cleaned["duration"] <= 0).sum())
    invalid_days = int((cleaned["days_left"] < 1).sum())
    if invalid_price > 0 or invalid_duration > 0 or invalid_days > 0:
        cleaned = cleaned[
            (cleaned["price"] > 0)
            & (cleaned["duration"] > 0)
            & (cleaned["days_left"] >= 1)
        ].reset_index(drop=True)

    # 6. Outlier detection (IQR method — documented, retained to preserve true Business fares)
    outlier_counts = {}
    for col in ["price", "duration", "days_left"]:
        q1 = cleaned[col].quantile(0.25)
        q3 = cleaned[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_counts[col] = int(((cleaned[col] < lower) | (cleaned[col] > upper)).sum())

    # 7. Save cleaned dataset & cleaning summary
    cleaned_path = REPORTS_DIR / "cleaned_airlines_dataset.csv"
    cleaned.to_csv(cleaned_path, index=False)

    summary_df = pd.DataFrame([
        {"Metric": "Total Records", "Before_Cleaning": raw_rows, "After_Cleaning": len(cleaned)},
        {"Metric": "Total Attributes", "Before_Cleaning": raw_cols, "After_Cleaning": cleaned.shape[1]},
        {"Metric": "Total Missing Values", "Before_Cleaning": raw_missing, "After_Cleaning": int(cleaned.isnull().sum().sum())},
        {"Metric": "Duplicate Records (excl. index)", "Before_Cleaning": exact_dups, "After_Cleaning": int(cleaned.duplicated().sum())},
        {"Metric": "Invalid Numeric Records", "Before_Cleaning": invalid_price + invalid_duration + invalid_days, "After_Cleaning": 0},
        {"Metric": "Price IQR Outliers (Retained)", "Before_Cleaning": outlier_counts["price"], "After_Cleaning": outlier_counts["price"]},
        {"Metric": "Duration IQR Outliers (Retained)", "Before_Cleaning": outlier_counts["duration"], "After_Cleaning": outlier_counts["duration"]},
    ])
    summary_path = REPORTS_DIR / "cleaning_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[INFO] Preprocessing complete. Cleaned shape: {cleaned.shape[0]:,} x {cleaned.shape[1]}.")
    return cleaned, summary_df


def generate_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for numeric attributes."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    stats = df[num_cols].describe().T
    stats["median"] = df[num_cols].median()
    stats["skewness"] = df[num_cols].skew()
    stats["iqr"] = stats["75%"] - stats["25%"]
    stats = stats[["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max", "iqr", "skewness"]]
    stats = stats.round(2)
    stats.index.name = "Feature"
    out_path = TABLES_DIR / "descriptive_statistics.csv"
    stats.to_csv(out_path)
    print(f"[INFO] Saved descriptive statistics to {out_path}")
    return stats


def generate_frequency_tables(df: pd.DataFrame) -> pd.DataFrame:
    """Generate frequency and percentage tables for key categorical variables."""
    cat_cols = ["airline", "class", "stops", "source_city", "destination_city", "departure_time", "arrival_time"]
    records = []
    for col in cat_cols:
        vc = df[col].value_counts()
        pct = (vc / len(df)) * 100
        for val in vc.index:
            records.append({
                "Feature": col,
                "Category": val,
                "Count": int(vc[val]),
                "Percentage": round(float(pct[val]), 2),
            })
    freq_df = pd.DataFrame(records)
    out_path = TABLES_DIR / "frequency_tables.csv"
    freq_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved frequency tables to {out_path}")
    return freq_df


def perform_bivariate_and_correlation_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute group-wise price statistics and numerical correlation matrix."""
    biv_rows = []
    for col in ["airline", "class", "stops", "source_city", "destination_city", "departure_time"]:
        grp = df.groupby(col)["price"].agg(["count", "mean", "median", "std", "min", "max"]).reset_index()
        grp.insert(0, "Group_By", col)
        grp.rename(columns={col: "Category"}, inplace=True)
        biv_rows.append(grp)
    biv_df = pd.concat(biv_rows, ignore_index=True)
    for c in ["mean", "median", "std"]:
        biv_df[c] = biv_df[c].round(2)
    biv_df.to_csv(TABLES_DIR / "bivariate_summary.csv", index=False)

    corr_df = df[["duration", "days_left", "price"]].corr().round(4)
    corr_df.to_csv(TABLES_DIR / "correlation_matrix.csv")
    print("[INFO] Saved bivariate summary and correlation matrix.")
    return biv_df, corr_df


def create_visualisations(df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
    """Generate 12 publication-quality PNG charts and save to Output/Graphs/."""
    palette_main = sns.color_palette("viridis", 6)

    # 1. Airline Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df["airline"].value_counts().index
    sns.countplot(data=df, x="airline", order=order, palette="viridis", ax=ax)
    ax.set_title("Figure 6.1 — Distribution of Flights by Airline")
    ax.set_xlabel("Airline")
    ax.set_ylabel("Number of Flights")
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "01_airline_distribution.png")
    plt.close(fig)

    # 2. Travel Class Distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    class_counts = df["class"].value_counts()
    colors = ["#2b5c8f", "#d95f02"]
    wedges, texts, autotexts = ax.pie(
        class_counts.values,
        labels=class_counts.index,
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * len(df) / 100)):,})",
        startangle=140,
        colors=colors,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontweight("bold")
    ax.set_title("Figure 6.2 — Distribution of Flights by Travel Class")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "02_class_distribution.png")
    plt.close(fig)

    # 3. Stops Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    stop_order = ["zero", "one", "two_or_more"]
    sns.countplot(data=df, x="stops", order=stop_order, palette="Set2", ax=ax)
    ax.set_title("Figure 6.3 — Distribution of Flights by Number of Stops")
    ax.set_xlabel("Number of Stops")
    ax.set_ylabel("Number of Flights")
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "03_stops_distribution.png")
    plt.close(fig)

    # 4. Source vs Destination City Distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    src_order = df["source_city"].value_counts().index
    sns.countplot(data=df, x="source_city", order=src_order, palette="Blues_d", ax=axes[0])
    axes[0].set_title("Flights by Source City")
    axes[0].set_xlabel("Source City")
    axes[0].set_ylabel("Number of Flights")
    axes[0].tick_params(axis="x", rotation=25)

    dst_order = df["destination_city"].value_counts().index
    sns.countplot(data=df, x="destination_city", order=dst_order, palette="Greens_d", ax=axes[1])
    axes[1].set_title("Flights by Destination City")
    axes[1].set_xlabel("Destination City")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=25)
    fig.suptitle("Figure 6.4 — Flight Volume Across Source and Destination Cities", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "04_source_destination_distribution.png")
    plt.close(fig)

    # 5. Departure vs Arrival Time Distribution
    time_order = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    sns.countplot(data=df, x="departure_time", order=time_order, palette="crest", ax=axes[0])
    axes[0].set_title("Departure Time Distribution")
    axes[0].set_xlabel("Departure Time Slot")
    axes[0].set_ylabel("Number of Flights")
    axes[0].tick_params(axis="x", rotation=30)

    sns.countplot(data=df, x="arrival_time", order=time_order, palette="flare", ax=axes[1])
    axes[1].set_title("Arrival Time Distribution")
    axes[1].set_xlabel("Arrival Time Slot")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=30)
    fig.suptitle("Figure 6.5 — Flight Distribution by Departure and Arrival Time Slots", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "05_departure_arrival_time.png")
    plt.close(fig)

    # 6. Ticket Price Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["price"], bins=50, kde=True, color="#2b5c8f", ax=ax)
    ax.axvline(df["price"].mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean: ₹{df['price'].mean():,.0f}")
    ax.axvline(df["price"].median(), color="green", linestyle="-.", linewidth=1.5, label=f"Median: ₹{df['price'].median():,.0f}")
    ax.set_title("Figure 6.6 — Distribution of Flight Ticket Prices (INR)")
    ax.set_xlabel("Ticket Price (INR)")
    ax.set_ylabel("Frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "06_price_distribution.png")
    plt.close(fig)

    # 7. Flight Duration Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df["duration"], bins=45, kde=True, color="#4c956c", ax=ax)
    ax.axvline(df["duration"].mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean: {df['duration'].mean():.2f} hrs")
    ax.axvline(df["duration"].median(), color="navy", linestyle="-.", linewidth=1.5, label=f"Median: {df['duration'].median():.2f} hrs")
    ax.set_title("Figure 6.7 — Distribution of Flight Duration (Hours)")
    ax.set_xlabel("Duration (Hours)")
    ax.set_ylabel("Frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "07_duration_distribution.png")
    plt.close(fig)

    # 8. Average Ticket Price by Airline
    fig, ax = plt.subplots(figsize=(9, 5))
    airline_price = df.groupby("airline")["price"].mean().sort_values(ascending=False)
    sns.barplot(x=airline_price.index, y=airline_price.values, palette="mako", ax=ax)
    ax.set_title("Figure 6.8 — Average Ticket Price by Airline")
    ax.set_xlabel("Airline")
    ax.set_ylabel("Average Price (INR)")
    for p in ax.patches:
        ax.annotate(f"₹{p.get_height():,.0f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "08_price_by_airline.png")
    plt.close(fig)

    # 9. Ticket Price by Airline and Class
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=df, x="airline", y="price", hue="class", estimator=np.mean, errorbar=None,
                order=airline_price.index, palette=["#2b5c8f", "#d95f02"], ax=ax)
    ax.set_title("Figure 6.9 — Average Ticket Price by Airline and Travel Class")
    ax.set_xlabel("Airline")
    ax.set_ylabel("Average Price (INR)")
    ax.legend(title="Class")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "09_price_by_class_and_airline.png")
    plt.close(fig)

    # 10. Ticket Price by Number of Stops
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.boxplot(data=df, x="stops", y="price", order=stop_order, palette="Set2", ax=ax)
    ax.set_title("Figure 6.10 — Ticket Price Distribution by Number of Stops")
    ax.set_xlabel("Number of Stops")
    ax.set_ylabel("Ticket Price (INR)")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "10_price_by_stops.png")
    plt.close(fig)

    # 11. Average Ticket Price vs Days Left Before Departure
    fig, ax = plt.subplots(figsize=(10, 5))
    days_price = df.groupby(["days_left", "class"])["price"].mean().reset_index()
    sns.lineplot(data=days_price, x="days_left", y="price", hue="class",
                 palette=["#d95f02", "#2b5c8f"], linewidth=2.2, ax=ax)
    ax.set_title("Figure 6.11 — Average Ticket Price vs. Days Left Before Departure")
    ax.set_xlabel("Days Left Before Departure")
    ax.set_ylabel("Average Price (INR)")
    ax.legend(title="Class")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "11_price_vs_days_left.png")
    plt.close(fig)

    # 12. Numerical Correlation Heatmap
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(corr_df, annot=True, fmt=".3f", cmap="coolwarm", center=0,
                square=True, linewidths=0.8, ax=ax)
    ax.set_title("Figure 6.12 — Correlation Heatmap of Numerical Attributes")
    fig.tight_layout()
    fig.savefig(GRAPHS_DIR / "12_correlation_heatmap.png")
    plt.close(fig)

    print("[INFO] Generated all 12 high-resolution visualisations in Output/Graphs/.")


def create_dashboard(df: pd.DataFrame, corr_df: pd.DataFrame) -> None:
    """Create a 2x2 executive summary dashboard image."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Airlines Flights Data — Executive Summary Dashboard (N = 300,153)",
                 fontsize=16, fontweight="bold", y=0.98)

    # Panel 1: Flights by Airline
    order = df["airline"].value_counts().index
    sns.countplot(data=df, x="airline", order=order, palette="viridis", ax=axes[0, 0])
    axes[0, 0].set_title("Flight Volume by Airline")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Flights")

    # Panel 2: Avg Price by Class & Airline
    sns.barplot(data=df, x="airline", y="price", hue="class", estimator=np.mean,
                errorbar=None, order=order, palette=["#2b5c8f", "#d95f02"], ax=axes[0, 1])
    axes[0, 1].set_title("Average Price by Airline & Class")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Avg Price (INR)")

    # Panel 3: Price vs Days Left
    days_price = df.groupby(["days_left", "class"])["price"].mean().reset_index()
    sns.lineplot(data=days_price, x="days_left", y="price", hue="class",
                 palette=["#d95f02", "#2b5c8f"], linewidth=2, ax=axes[1, 0])
    axes[1, 0].set_title("Price Trend by Days Left Before Departure")
    axes[1, 0].set_xlabel("Days Left")
    axes[1, 0].set_ylabel("Avg Price (INR)")

    # Panel 4: Correlation Heatmap
    sns.heatmap(corr_df, annot=True, fmt=".3f", cmap="coolwarm", center=0,
                square=True, linewidths=0.8, ax=axes[1, 1])
    axes[1, 1].set_title("Numerical Correlation Matrix")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = DASHBOARD_DIR / "airlines_analysis_dashboard.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[INFO] Saved dashboard to {out_path}")


def generate_findings(df: pd.DataFrame, corr_df: pd.DataFrame) -> str:
    """Generate evidence-based key findings report directly from computed statistics."""
    top_airline = df["airline"].value_counts().idxmax()
    top_airline_cnt = int(df["airline"].value_counts().max())
    top_airline_pct = top_airline_cnt / len(df) * 100

    econ_mean = df.loc[df["class"] == "Economy", "price"].mean()
    bus_mean = df.loc[df["class"] == "Business", "price"].mean()
    bus_ratio = bus_mean / econ_mean

    last_min_price = df.loc[df["days_left"] <= 2, "price"].mean()
    advance_price = df.loc[df["days_left"] >= 15, "price"].mean()

    one_stop_pct = (df["stops"] == "one").mean() * 100
    corr_dur_price = corr_df.loc["duration", "price"]
    corr_days_price = corr_df.loc["days_left", "price"]

    findings = [
        "=" * 72,
        "AIRLINES FLIGHTS DATA — KEY ANALYTICAL FINDINGS",
        "=" * 72,
        f"1. Dataset Scale & Quality: {len(df):,} valid flight records across 11 analytical attributes with 0 missing values and 0 duplicate rows.",
        f"2. Market Concentration: {top_airline} operates the highest share of listed flights ({top_airline_cnt:,} flights, {top_airline_pct:.2f}%), followed by Air_India ({int((df['airline']=='Air_India').sum()):,}).",
        f"3. Travel Class Price Gap: Business class averages ₹{bus_mean:,.2f} compared to ₹{econ_mean:,.2f} for Economy — a {bus_ratio:.2f}x premium. Only Vistara and Air_India offer Business class.",
        f"4. Booking Window Effect: Flights booked 1–2 days before departure average ₹{last_min_price:,.2f}, compared to ₹{advance_price:,.2f} when booked 15+ days in advance.",
        f"5. Route & Stoppage Structure: One-stop flights dominate the dataset ({one_stop_pct:.2f}%), with Delhi and Mumbai serving as the busiest source and destination hubs.",
        f"6. Numerical Correlations: Duration shows a weak-to-moderate positive correlation with price (r = {corr_dur_price:.3f}), while days_left shows a weak negative correlation with price (r = {corr_days_price:.3f}).",
    ]
    text = "\n".join(findings)
    out_path = REPORTS_DIR / "key_findings.txt"
    out_path.write_text(text, encoding="utf-8")
    print(f"[INFO] Saved key findings to {out_path}")
    return text


def main() -> None:
    """Run the complete Airlines Flights Data analysis pipeline."""
    try:
        create_output_directories()
        raw_df = load_dataset(DATASET_PATH)
        inspect_dataset(raw_df)
        analyse_missing_values(raw_df)
        cleaned_df, _ = preprocess_data(raw_df)
        generate_descriptive_statistics(cleaned_df)
        generate_frequency_tables(cleaned_df)
        _, corr_df = perform_bivariate_and_correlation_analysis(cleaned_df)
        create_visualisations(cleaned_df, corr_df)
        create_dashboard(cleaned_df, corr_df)
        findings = generate_findings(cleaned_df, corr_df)
        print("\n" + findings)
        print("\n[SUCCESS] Pipeline completed successfully.")
    except Exception as exc:
        print(f"[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
