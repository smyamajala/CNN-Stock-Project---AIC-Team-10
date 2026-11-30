
import os
import pandas as pd
import yfinance as yf
import mplfinance as mpf


# ==========================================
# 1. CONFIGURATION: SMALL SAMPLE
# ==========================================

TICKERS = [
    "AAPL",
    "MSFT",
    "AMZN",
    "GOOGL",
    "NVDA"
]

START_DATE = "2020-01-01"
END_DATE = "2021-01-01"

WINDOW = 20
FORWARD = 5
STEP = 20

OUTPUT_DIR = "sample_candlesticks"
MANIFEST_FILE = "sample_manifest.csv"
CACHE_FILE = "sample_prices.pkl"

REQUIRED_COLUMNS = [
    "Open", "High", "Low", "Close", "Volume"
]


# ==========================================
# 2. CREATE OUTPUT FOLDERS
# ==========================================

os.makedirs(
    os.path.join(OUTPUT_DIR, "UP"),
    exist_ok=True
)

os.makedirs(
    os.path.join(OUTPUT_DIR, "DOWN"),
    exist_ok=True
)


# ==========================================
# 3. NORMALIZE PRICE DATA
# ==========================================

def normalize_data(raw_data):

    prices = {}

    # Case 1: Dictionary of ticker DataFrames
    if isinstance(raw_data, dict):

        for ticker, data in raw_data.items():

            if not isinstance(ticker, str):
                continue

            if not isinstance(data, pd.DataFrame):
                continue

            prices[ticker] = data.copy()

    # Case 2: Combined DataFrame with MultiIndex columns
    elif isinstance(raw_data, pd.DataFrame):

        if isinstance(raw_data.columns, pd.MultiIndex):

            level0 = raw_data.columns.get_level_values(0)
            level1 = raw_data.columns.get_level_values(1)

            for ticker in TICKERS:

                if ticker in level0:
                    data = raw_data[ticker].copy()

                elif ticker in level1:
                    data = raw_data.xs(
                        ticker,
                        axis=1,
                        level=1
                    ).copy()

                else:
                    continue

                prices[ticker] = data

        else:
            print("Unrecognized DataFrame cache format.")

    else:
        print("Unrecognized cache format.")

    # Standardize each ticker
    cleaned_prices = {}

    for ticker, data in prices.items():

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(-1)

        data = data.loc[:, ~data.columns.duplicated()]

        if not all(
            col in data.columns
            for col in REQUIRED_COLUMNS
        ):
            print(f"Skipping {ticker}: missing columns.")
            continue

        data = data[REQUIRED_COLUMNS].copy()
        data = data.dropna()
        data = data.sort_index()

        # Restrict data to the sample date range
        data = data.loc[
            (data.index >= START_DATE) &
            (data.index < END_DATE)
        ]

        if not data.empty:
            cleaned_prices[ticker] = data

    return cleaned_prices


# ==========================================
# 4. DOWNLOAD / LOAD PRICE DATA
# ==========================================

def download_data():

    # Try loading the sample cache
    if os.path.exists(CACHE_FILE):

        print("Loading sample price cache...")

        try:

            cached_data = pd.read_pickle(CACHE_FILE)
            prices = normalize_data(cached_data)

            if prices:
                print(
                    f"Loaded {len(prices)} tickers from cache."
                )
                return prices

            print("Cache was empty or unusable.")

        except Exception as e:
            print(f"Cache error: {e}")

    # Download fresh data
    print("\nDownloading sample stock data...")

    prices = {}

    for ticker in TICKERS:

        print(f"Downloading {ticker}...")

        try:

            data = yf.download(
                ticker,
                start=START_DATE,
                end=END_DATE,
                auto_adjust=True,
                progress=False
            )

            if data.empty:
                print(f"No data found for {ticker}.")
                continue

            if isinstance(data.columns, pd.MultiIndex):

                # Single ticker downloads can also have MultiIndex
                if ticker in data.columns.get_level_values(0):
                    data = data[ticker].copy()

                elif ticker in data.columns.get_level_values(1):
                    data = data.xs(
                        ticker,
                        axis=1,
                        level=1
                    ).copy()

            data.columns = [
                col[-1] if isinstance(col, tuple) else col
                for col in data.columns
            ]

            data = data.loc[
                :,
                ~data.columns.duplicated()
            ]

            if not all(
                col in data.columns
                for col in REQUIRED_COLUMNS
            ):
                print(f"Missing columns for {ticker}.")
                continue

            data = data[REQUIRED_COLUMNS].copy()
            data = data.dropna()
            data = data.sort_index()

            prices[ticker] = data

        except Exception as e:
            print(f"Error downloading {ticker}: {e}")

    # Save sample cache
    pd.to_pickle(prices, CACHE_FILE)

    print(
        f"\nDownloaded {len(prices)} tickers."
    )

    return prices


# ==========================================
# 5. GENERATE CANDLESTICK IMAGES
# ==========================================

def generate_images(prices):

    manifest_rows = []

    total_images = 0
    up_count = 0
    down_count = 0

    for ticker, data in prices.items():

        print(f"\nGenerating images for {ticker}...")

        data = data.sort_index()

        if len(data) < WINDOW + FORWARD:
            print(f"Not enough data for {ticker}.")
            continue

        for i in range(
            0,
            len(data) - WINDOW - FORWARD + 1,
            STEP
        ):

            # Input: 20 trading days
            window_data = data.iloc[
                i:i + WINDOW
            ]

            end_index = i + WINDOW - 1

            # Target: close 5 trading days after input window
            target_index = end_index + FORWARD

            start_date = window_data.index[0]
            end_date = window_data.index[-1]
            target_date = data.index[target_index]

            start_str = start_date.strftime("%Y-%m-%d")
            end_str = end_date.strftime("%Y-%m-%d")
            target_str = target_date.strftime("%Y-%m-%d")

            current_close = data["Close"].iloc[end_index]
            future_close = data["Close"].iloc[target_index]

            # Assign label
            if future_close > current_close:
                label = "UP"
            else:
                label = "DOWN"

            filename = (
                f"{ticker}_{start_str}_{end_str}.png"
            )

            image_path = os.path.join(
                OUTPUT_DIR,
                label,
                filename
            )

            # Generate image if it doesn't already exist
            if not os.path.exists(image_path):

                try:

                    mpf.plot(
                        window_data,
                        type="candle",
                        style="yahoo",
                        volume=False,
                        axisoff=True,
                        figsize=(3, 3),
                        savefig={
                            "fname": image_path,
                            "dpi": 100,
                            "bbox_inches": "tight",
                            "pad_inches": 0
                        }
                    )

                except Exception as e:

                    print(
                        f"Error generating {filename}: {e}"
                    )
                    continue

            # Record metadata
            manifest_rows.append({

                "filename": filename,
                "ticker": ticker,
                "label": label,
                "start_date": start_str,
                "end_date": end_str,
                "target_date": target_str

            })

            total_images += 1

            if label == "UP":
                up_count += 1
            else:
                down_count += 1

    # ======================================
    # 6. SAVE MANIFEST
    # ======================================

    manifest = pd.DataFrame(
        manifest_rows,
        columns=[
            "filename",
            "ticker",
            "label",
            "start_date",
            "end_date",
            "target_date"
        ]
    )

    manifest.to_csv(
        MANIFEST_FILE,
        index=False
    )

    # ======================================
    # 7. PRINT SUMMARY
    # ======================================

    print("\n========================================")
    print("SAMPLE IMAGE GENERATION COMPLETE")
    print("========================================")

    print(f"Total images: {total_images}")
    print(f"UP images: {up_count}")
    print(f"DOWN images: {down_count}")

    if total_images > 0:

        print(
            f"UP percentage: "
            f"{up_count / total_images * 100:.2f}%"
        )

        print(
            f"DOWN percentage: "
            f"{down_count / total_images * 100:.2f}%"
        )

    print(f"\nManifest saved to: {MANIFEST_FILE}")


# ==========================================
# 8. MAIN
# ==========================================

if __name__ == "__main__":

    prices = download_data()

    if not prices:

        print("No valid stock data found.")

    else:

        generate_images(prices)
