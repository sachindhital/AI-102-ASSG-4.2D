import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
import logging
import mlflow


def main():
    """Main function of the script."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, help="path to input data")
    parser.add_argument("--test_train_ratio", type=float, required=False, default=0.25)
    parser.add_argument("--train_data", type=str, help="path to train data")
    parser.add_argument("--test_data", type=str, help="path to test data")
    args = parser.parse_args()

    mlflow.start_run()

    print(" ".join(f"{k}={v}" for k, v in vars(args).items()))
    print("📄 Input data path:", args.data)

    # Load CSV
    #df = pd.read_csv(args.data, header=0)
    df = pd.read_csv(args.data, skipinitialspace=True,header=0)

    df['class'] = df['class'].str.strip()

    # Separate features and target
    X = df.drop(columns=["class"])
    Y = df["class"].map({'<=50K': 0, '>50K': 1})
    X_encoded = pd.get_dummies(X, drop_first=True)

    # Combine features + target for final dataset
    df_encoded = X_encoded.copy()
    df_encoded["class"] = Y

    # Log metrics
    mlflow.log_metric("num_samples", df.shape[0])
    mlflow.log_metric("num_features", X_encoded.shape[1])

    # Train-test split
    train_df, test_df = train_test_split(df_encoded, test_size=args.test_train_ratio)

    # Save output
    train_df.to_csv(os.path.join(args.train_data, "data.csv"), index=False)
    test_df.to_csv(os.path.join(args.test_data, "data.csv"), index=False)

    mlflow.end_run()
    print("✅ Data preprocessing complete.")

if __name__ == "__main__":
    main()
