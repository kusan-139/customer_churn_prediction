import urllib.request
import os

def download_dataset():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    data_dir = "data"
    file_path = os.path.join(data_dir, "Telco-Customer-Churn.csv")

    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    print(f"Downloading dataset from {url}...")
    urllib.request.urlretrieve(url, file_path)
    print(f"Dataset downloaded successfully to {file_path}")

if __name__ == "__main__":
    download_dataset()
