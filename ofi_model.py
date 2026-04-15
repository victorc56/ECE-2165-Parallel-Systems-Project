
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

def load_dataset(message_path, ob_path, levels):
    
    
    msg_cols = ["timestamp", "event_type", "order_id", "size", "price", "direction"]
    msg = pd.read_csv(message_path, header=None, names=msg_cols)
    msg["price"] = msg["price"] / 10_000 #price is multiplied by 10000 in csv
    
    ob_cols = []
    for i in range(1, levels + 1):
        ob_cols += [f"ask_price_{i}", f"ask_size_{i}", f"bid_price_{i}", f"bid_size_{i}"]
    ob = pd.read_csv(ob_path, header=None, names=ob_cols)
    
    
    for i in range(1, levels + 1):
        ob[f"ask_price_{i}"] = ob[f"ask_price_{i}"] / 10_000
        ob[f"bid_price_{i}"] = ob[f"bid_price_{i}"] / 10_000
        
    df = pd.concat([msg.reset_index(drop=True), ob.reset_index(drop=True)], axis=1)
    #len(df)
    return df


def level_weights(levels, decay):
    
    idx = np.arange(1, levels + 1, dtype=float)

    w = np.exp(-decay * idx)
        
    return w / w.sum()          


def compute_input_params(df, levels, short_window, long_window, weight_decay):
    
    #input parameters
    #OFI 
    #Trade imbalance
    #Book pressure
    #spread
    #shorterm OFI moving average
    #longterm OFI moving average
    #OFI acceleration
    

    weights = level_weights(levels, weight_decay)
    
    df["midprice"] = (df["ask_price_1"] + df["bid_price_1"]) / 2
    
    df["spread"] = df["ask_price_1"] - df["bid_price_1"] 
    
    # --- OFI (standard formulation) ---
    ofi_total = pd.Series(0.0, index=df.index)
    for i in range(1, levels + 1):
        bp = df[f"bid_price_{i}"]
        bs = df[f"bid_size_{i}"]
        ap = df[f"ask_price_{i}"]
        as_ = df[f"ask_size_{i}"]

        prev_bp = bp.shift(1)
        prev_bs = bs.shift(1)
        prev_ap = ap.shift(1)
        prev_as = as_.shift(1)

        # Full OFI: account for price improvement, same price, and price deterioration
        d_bid = np.where(bp > prev_bp, bs,
                 np.where(bp == prev_bp, bs - prev_bs,
                          -prev_bs))

        d_ask = np.where(ap < prev_ap, as_,
                 np.where(ap == prev_ap, as_ - prev_as,
                          -prev_as))

        d_bid = pd.Series(d_bid, index=df.index).fillna(0)
        d_ask = pd.Series(d_ask, index=df.index).fillna(0)

        ofi_level = d_bid - d_ask
        ofi_total += ofi_level * weights[i - 1]
    
    # Per-row weighted total size for normalisation
    w_total_size = pd.Series(0.0, index=df.index)
    for i in range(1, levels + 1):
        w_total_size += (df[f"bid_size_{i}"] + df[f"ask_size_{i}"]) * weights[i - 1]

    df["ofi"] = ofi_total / (w_total_size.replace(0, 1))
    
    #trade imbalance
    # (buy aggressor volume - seller aggressor volume ) / Total volume
    is_exec = df["event_type"].isin([4, 5])
    df["buy_vol"]  = np.where(is_exec & (df["direction"] ==  1), df["size"], 0)
    df["sell_vol"] = np.where(is_exec & (df["direction"] == -1), df["size"], 0)
    roll_buy  = df["buy_vol"].rolling(short_window, min_periods=1).sum()
    roll_sell = df["sell_vol"].rolling(short_window, min_periods=1).sum()
    df["trade_imbalance"] = (roll_buy - roll_sell) / (roll_buy + roll_sell + 1)
    
    
    # Book pressure (per-row weighted depths) 
    w_bid_depth = pd.Series(0.0, index=df.index)
    w_ask_depth = pd.Series(0.0, index=df.index)
    for i in range(1, levels + 1):
        w_bid_depth += df[f"bid_size_{i}"] * weights[i - 1]
        w_ask_depth += df[f"ask_size_{i}"] * weights[i - 1]

    df["book_pressure"] = (w_bid_depth - w_ask_depth) / (w_bid_depth + w_ask_depth + 1)
    
    
    # Moving averages on OFI 
    df["ofi_short_ma"] = df["ofi"].rolling(short_window, min_periods=1).mean()
    df["ofi_long_ma"]  = df["ofi"].rolling(long_window, min_periods=1).mean()
    df["ofi_rolling"] = df["ofi"].rolling(short_window, min_periods=1).sum()
    
    
    # OFI acceleration (short-term change in OFI) 
    df["ofi_accel"] = df["ofi_short_ma"].diff().fillna(0)

    # Midprice moving averages 
    df["mid_short_ma"] = df["midprice"].rolling(short_window, min_periods=1).mean()
    df["mid_long_ma"]  = df["midprice"].rolling(long_window, min_periods=1).mean()
    
    
    df = df.iloc[1:].reset_index(drop=True)
    
    return df

def label_signals(df, horizon, threshold): 
    
    future_mid = df["midprice"].shift(-horizon)
    df["future_return"] = (future_mid - df["midprice"]) / df["midprice"]

    conditions = [
        df["future_return"] > threshold,
        df["future_return"] < -threshold,
    ]
    choices = ["BUY", "SELL"]
    df["signal"] = np.select(conditions, choices, default="HOLD")

    # Drop rows where label is undefined (tail of dataset)
    df = df.dropna(subset=["future_return"]).copy()

    return df   
    
# mp = 'AMZN_2012-06-21_34200000_57600000_message_5.csv'
# obp = 'AMZN_2012-06-21_34200000_57600000_orderbook_5.csv'



# df = load_dataset(mp, obp, 5)
# print(df['bid_price_1'])



def train_xgboost(df, feature_cols, test_size, random_state):
    #split data temporally(train using older updates, test on new ones)

    le = LabelEncoder()
    df["label"] = le.fit_transform(df["signal"])  

    X = df[feature_cols].values
    y = df["label"].values

    
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Handle class imbalance with sample weights
    class_counts = np.bincount(y_train, minlength=len(le.classes_))
    total = len(y_train)
    class_weights = total / (len(le.classes_) * class_counts.clip(min=1))
    sample_weights = class_weights[y_train]

    model = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(le.classes_),
        eval_metric="mlogloss",
        use_label_encoder=False,
        booster = "gbtree",
        random_state=random_state,
        num_parallel_tree = 100
    )

    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    y_pred = model.predict(X_test)

    print("CLASSIFICATION REPORT")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("CONFUSION MATRIX")
    print(confusion_matrix(y_test, y_pred))

    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")

    return model, le



if __name__ == "__main__":
    
    

    FEATURE_COLS = [
        "ofi",
        "trade_imbalance",
        "book_pressure",
        "spread",
        "ofi_short_ma",
        "ofi_long_ma",
        "ofi_rolling",
        "ofi_accel",
        "mid_short_ma",
        "mid_long_ma",
    ]

    MP  = "AMZN_2012-06-21_34200000_57600000_message_5.csv"
    OBP = "AMZN_2012-06-21_34200000_57600000_orderbook_5.csv"
    LEVELS = 5
    SHORT_WINDOW = 50
    LONG_WINDOW = 200
    WEIGHT_DECAY = 0.5
    HORIZON = 50
    THRESHOLD = 0.0002
    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    print("Loading data …")
    df = load_dataset(MP, OBP, LEVELS)

    print("Computing features …")
    df = compute_input_params(df, LEVELS, SHORT_WINDOW, LONG_WINDOW, WEIGHT_DECAY)

    print("Labelling signals …")
    df = label_signals(df, HORIZON, THRESHOLD)

    print(f"Dataset size after labelling: {len(df):,} rows")
    print(f"Class distribution:\n{df['signal'].value_counts()}\n")

    model, label_encoder = train_xgboost(df,FEATURE_COLS, TEST_SIZE, RANDOM_STATE)
    
    
    #TODO 
    '''
    Still need to calculate the quantity and price
    both can be done by using the trees confidence score
    
    Price
        - If the confidence is high you can be agressive and use the best price
        - If its lower then you can be more passive and use a price between the best and midprice
    
    Quantity
        -  Kelly Criterion
        -  f = p/l - q/g
        - f  is the fraction of the assets
        - p is the probability that the investment increases in value
        - q = 1 - p (loss)
        - l  is the fraction that is gained in a positive outcome (final - original) / original
        - g is the fraction that is lost in a negative outcome   (original - final) / original
    '''