import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from dataclasses import dataclass
from typing import Optional

# Reuse data pipeline from ofi_model.py
from ofi_model import load_dataset, compute_input_params, label_signals


# ──────────────────────────────────────────────────────────────────────────────
# Manual Decision Tree
# ──────────────────────────────────────────────────────────────────────────────
# Each node tests one feature against a threshold.
# If feature <= threshold  →  go left
# If feature >  threshold  →  go right
# Leaf nodes return "BUY", "HOLD", or "SELL"
#
# Tree logic (domain-driven):
#
#                         [ofi <= -0.05]
#                        /              \
#             [trade_imb <= -0.10]    [ofi <= 0.05]
#            /           \           /             \
#      [spread<=0.02]  HOLD  [trade_imb<=-0.05]  [trade_imb>=0.10]
#       /        \           /         \           /          \
#     SELL      HOLD       HOLD     [book_pr]    [ofi_sma]   HOLD
#                                  /      \      /      \
#                                HOLD    SELL   BUY    HOLD
#                                               ...
#
# Full tree is defined below via Node objects — edit thresholds here to tune.
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Node:
    # Internal node fields
    feature:   Optional[str] = None
    threshold: Optional[float] = None
    left:      Optional["Node"] = None   # feature <= threshold
    right:     Optional["Node"] = None   # feature >  threshold
    # Leaf field
    label:     Optional[str] = None      # "BUY", "HOLD", or "SELL"

    def is_leaf(self):
        return self.label is not None

    def predict_one(self, row: dict) -> str:
        if self.is_leaf():
            return self.label
        if row[self.feature] <= self.threshold:
            return self.left.predict_one(row)
        else:
            return self.right.predict_one(row)


def leaf(label: str) -> Node:
    return Node(label=label)


def split(feature: str, threshold: float, left: Node, right: Node) -> Node:
    return Node(feature=feature, threshold=threshold, left=left, right=right)


# ──────────────────────────────────────────────────────────────────────────────
# Tree definition
#
# Reading guide:
#   split("ofi", -0.05, left=..., right=...)
#   means:
#       if ofi <= -0.05  →  take the LEFT branch  (bearish OFI)
#       if ofi >  -0.05  →  take the RIGHT branch
#
# Features available:
#   ofi, trade_imbalance, book_pressure, spread,
#   ofi_short_ma, ofi_long_ma, ofi_rolling, ofi_accel,
#   mid_short_ma, mid_long_ma
# ──────────────────────────────────────────────────────────────────────────────

MANUAL_TREE = split("ofi", -0.05,

    # ── LEFT: OFI is negative (sell-side pressure) ────────────────────────────
    left=split("trade_imbalance", -0.10,

        # Strong sell signal: OFI negative AND trade flow is sell-heavy
        left=split("spread", 0.02,
            # Tight spread: more likely a genuine sell signal
            left=split("book_pressure", -0.15,
                left=leaf("SELL"),      # deep negative book pressure → confident SELL
                right=leaf("HOLD"),
            ),
            # Wide spread: liquidity thin, be cautious
            right=leaf("HOLD"),
        ),

        # OFI negative but trade flow is not yet sell-heavy → wait
        right=split("ofi_short_ma", -0.08,
            left=split("ofi_accel", 0.0,
                # OFI short MA negative and still falling
                left=leaf("SELL"),
                # OFI short MA negative but bouncing
                right=leaf("HOLD"),
            ),
            right=leaf("HOLD"),
        ),
    ),

    # ── RIGHT: OFI is not negative ────────────────────────────────────────────
    right=split("ofi", 0.05,

        # ── MID: OFI is near zero → likely HOLD ───────────────────────────────
        left=split("trade_imbalance", -0.05,
            # Trade flow slightly sell-heavy despite neutral OFI
            left=split("book_pressure", -0.20,
                left=leaf("SELL"),      # book is heavily on the ask side
                right=leaf("HOLD"),
            ),
            right=split("trade_imbalance", 0.05,
                left=leaf("HOLD"),
                # Trade flow slightly buy-heavy: check book confirms
                right=split("book_pressure", 0.20,
                    left=leaf("HOLD"),
                    right=leaf("BUY"),  # book also tilted bid-side → BUY
                ),
            ),
        ),

        # ── RIGHT: OFI is positive (buy-side pressure) ────────────────────────
        right=split("trade_imbalance", 0.10,

            # OFI positive but trade flow not yet buy-heavy → wait for confirmation
            left=split("ofi_short_ma", 0.08,
                left=leaf("HOLD"),
                right=split("ofi_accel", 0.0,
                    # Short MA positive but momentum fading
                    left=leaf("HOLD"),
                    # Short MA positive and accelerating
                    right=leaf("BUY"),
                ),
            ),

            # Strong buy signal: OFI positive AND trade flow is buy-heavy
            right=split("spread", 0.02,
                # Tight spread: genuine buy signal
                left=split("book_pressure", 0.15,
                    left=leaf("HOLD"),
                    right=leaf("BUY"),  # book depth confirms
                ),
                # Wide spread: liquidity thin, be cautious
                right=leaf("HOLD"),
            ),
        ),
    ),
)


def predict(tree: Node, df: pd.DataFrame) -> np.ndarray:
    row_dicts = df.to_dict(orient="records")
    return np.array([tree.predict_one(r) for r in row_dicts])


# ──────────────────────────────────────────────────────────────────────────────
# Tree introspection utilities
# ──────────────────────────────────────────────────────────────────────────────

def print_tree(node: Node, indent: int = 0, branch: str = ""):
    prefix = "    " * indent + (branch + " " if branch else "")
    if node.is_leaf():
        print(f"{prefix}→ {node.label}")
    else:
        print(f"{prefix}[{node.feature} <= {node.threshold}]")
        print_tree(node.left,  indent + 1, "T")
        print_tree(node.right, indent + 1, "F")


def tree_depth(node: Node) -> int:
    if node.is_leaf():
        return 0
    return 1 + max(tree_depth(node.left), tree_depth(node.right))


def count_leaves(node: Node) -> int:
    if node.is_leaf():
        return 1
    return count_leaves(node.left) + count_leaves(node.right)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "ofi", "trade_imbalance", "book_pressure", "spread",
    "ofi_short_ma", "ofi_long_ma", "ofi_rolling",
    "ofi_accel", "mid_short_ma", "mid_long_ma",
]

MP  = "AMZN_2012-06-21_34200000_57600000_message_5.csv"
OBP = "AMZN_2012-06-21_34200000_57600000_orderbook_5.csv"

LEVELS       = 5
SHORT_WINDOW = 50
LONG_WINDOW  = 200
WEIGHT_DECAY = 0.5
HORIZON      = 50
THRESHOLD    = 0.0002
TEST_SIZE    = 0.2

if __name__ == "__main__":

    print("── Tree structure ──────────────────────────────────────────")
    print_tree(MANUAL_TREE)
    print(f"\nDepth  : {tree_depth(MANUAL_TREE)}")
    print(f"Leaves : {count_leaves(MANUAL_TREE)}")

    print("\n── Loading data ────────────────────────────────────────────")
    df = load_dataset(MP, OBP, LEVELS)
    df = compute_input_params(df, LEVELS, SHORT_WINDOW, LONG_WINDOW, WEIGHT_DECAY)
    df = label_signals(df, HORIZON, THRESHOLD)

    print(f"Dataset: {len(df):,} rows")
    print(f"Class distribution:\n{df['signal'].value_counts()}\n")

    # Temporal split — same as ofi_model.py
    split_idx = int(len(df) * (1 - TEST_SIZE))
    test_df   = df.iloc[split_idx:].reset_index(drop=True)

    print(f"Test set: {len(test_df):,} rows\n")

    print("── Running test set through manual tree ────────────────────")
    y_pred = predict(MANUAL_TREE, test_df[FEATURE_COLS])
    y_true = test_df["signal"].values

    print("CLASSIFICATION REPORT")
    print(classification_report(y_true, y_pred, labels=["BUY", "HOLD", "SELL"]))

    print("CONFUSION MATRIX  (rows=true, cols=pred)")
    cm = confusion_matrix(y_true, y_pred, labels=["BUY", "HOLD", "SELL"])
    print(pd.DataFrame(cm, index=["BUY","HOLD","SELL"], columns=["BUY","HOLD","SELL"]))

    print(f"\nAccuracy: {accuracy_score(y_true, y_pred):.4f}")

    # Per-class prediction breakdown
    print("\n── Prediction distribution ─────────────────────────────────")
    pred_series = pd.Series(y_pred)
    print(pred_series.value_counts())