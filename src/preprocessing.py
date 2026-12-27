from pathlib import Path
import pandas as pd
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data/raw/2026/listings.csv.gz"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data/processed/listings_2026.csv"

SELECTED_COLUMNS = [
    # Metadata
    "id",
    "host_id",

    # Geographical features
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "latitude",
    "longitude",

    # Property characteristics
    "property_type",
    "room_type",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms_text",
    "amenities",

    # Host characteristics
    "hosts_time_as_host_months",
    "host_is_superhost",
    "host_identity_verified",
    "calculated_host_listings_count",

    # Booking characteristics
    "minimum_nights",
    "maximum_nights",
    "availability_365",

    # Review characteristics
    "number_of_reviews",
    "number_of_reviews_ltm",
    "reviews_per_month",
    "review_scores_rating",

    # Target variable
    "price"
]

AMENITY_GROUPS = {
    "has_wifi": {"wifi"},
    "has_kitchen": {"kitchen"},
    "has_air_conditioning": {"air conditioning"},
    "has_heating": {"heating"},
    "has_workspace": {"dedicated workspace"},
    "has_self_check_in": {"self check-in"},
    "has_free_parking": {"free street parking","free parking on premises"},
    "has_bathtub": {"bathtub"}
}


def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Check listing identifiers remain unique
    if df["id"].duplicated().any():
        raise ValueError("Duplicate listing IDs detected.")

    # Remove completely empty columns
    df = df.dropna(axis=1, how="all")

    # Convert formatted prices into numerical values
    df["price"] = pd.to_numeric(df["price"].str.replace(r"[$,]", "", regex=True),errors="raise")

    # Treat non-positive prices as missing
    df["price"] = df["price"].where(df["price"] > 0)

    return df

def select_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[SELECTED_COLUMNS].copy()

def extract_bathroom_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    bathroom_text = df["bathrooms_text"].str.lower()

    # Extract numerical bathroom counts
    df["bathrooms"] = bathroom_text.str.extract(r"(\d+(?:\.\d+)?)",expand=False).astype(float)

    # Handle half-bath descriptions without numerical values
    half_bath_mask = bathroom_text.str.contains("half-bath", na=False)
    df.loc[half_bath_mask, "bathrooms"] = 0.5

    # Identify explicitly shared bathrooms
    df["shared_bathroom"] = bathroom_text.str.contains("shared").astype("Int64")
    df = df.drop(columns=["bathrooms_text"])

    return df

def extract_amenity_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    amenity_sets = df["amenities"].apply(
        lambda value: {
            amenity.strip().lower()
            for amenity in json.loads(value)
        }
    )

    # Count distinct amenities
    df["amenity_count"] = amenity_sets.apply(len)

    # Generate binary amenity indicators
    for feature, amenities in AMENITY_GROUPS.items():
        df[feature] = amenity_sets.apply(
            lambda values: int(bool(values & amenities))
        )

    df = df.drop(columns=["amenities"])

    return df

def encode_host_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    binary_columns = [
        "host_is_superhost",
        "host_identity_verified"
    ]

    for column in binary_columns:
        df[column] = df[column].map({
            "t": 1,
            "f": 0
        }).astype("Int64")

    return df

def main():
    raw_df = load_data(RAW_DATA_PATH)
    cleaned_df = clean_data(raw_df)
    cleaned_df = select_features(cleaned_df)
    cleaned_df = extract_bathroom_features(cleaned_df)
    cleaned_df = extract_amenity_features(cleaned_df)
    cleaned_df = encode_host_features(cleaned_df)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(PROCESSED_DATA_PATH, index=False)

    print(f"Original shape: {raw_df.shape}")
    print(f"Cleaned shape: {cleaned_df.shape}")
    print(f"Valid prices: {cleaned_df['price'].notna().sum():,}")
    print(f"Missing prices: {cleaned_df['price'].isna().sum():,}")
    print(f"Saved to: {PROCESSED_DATA_PATH}")


if __name__ == "__main__":
    main()