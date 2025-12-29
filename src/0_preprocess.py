import boto3
from tqdm import tqdm
import pandas as pd
import zipfile
from pathlib import Path
import yaml

s3 = boto3.client("s3")


def download_file_from_s3(filename="", bucketname=""):
    def progress_callback(bytes_amount):
        progress.update(bytes_amount)

    meta = s3.head_object(Bucket=bucketname, Key=filename)
    total_size = meta["ContentLength"]
    progress = tqdm(
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    )
    s3.download_file(bucketname, filename, filename, Callback=progress_callback)
    return filename


def prepare_df(curr_path, train, valid):

    with zipfile.ZipFile(train, "r") as z:
        z.extractall(curr_path)

    with zipfile.ZipFile(valid, "r") as z:
        z.extractall(curr_path)

    train_base = curr_path / "ImageClef-2019-VQA-Med-Training"
    val_base = curr_path / "ImageClef-2019-VQA-Med-Validation"

    with open(train_base / "All_QA_Pairs_train.txt", "r", encoding="utf-8") as f:
        train_file = f.read()
    with open(val_base / "All_QA_Pairs_val.txt", "r", encoding="utf-8") as f:
        val_file = f.read()

    train_pairs = train_file.split("\n")
    val_pairs = val_file.split("\n")

    train_dct = {"image": [], "question": [], "answer": []}
    val_dct = {"image": [], "question": [], "answer": []}

    for pr in train_pairs:
        pr = pr.split("|")
        train_dct["image"].append(pr[0] + ".jpg")
        train_dct["question"].append(pr[1])
        train_dct["answer"].append(pr[2])

    for pr in val_pairs:
        pr = pr.split("|")
        val_dct["image"].append(pr[0] + ".jpg")
        val_dct["question"].append(pr[1])
        val_dct["answer"].append(pr[2])

    train_df = pd.DataFrame(train_dct)
    val_df = pd.DataFrame(val_dct)

    print(train_df.shape, val_df.shape)

    return train_df, val_df


def upload_file_to_s3(file_path, bucket, object_name):
    s3.upload_file(file_path, bucket, object_name)


def save_files_to_s3(curr_path, train_df, val_df):
    train_df.to_csv(curr_path / "train.csv", index=False)
    val_df.to_csv(curr_path / "val.csv", index=False)

    upload_file_to_s3(curr_path / "train.csv", "pankaj-blip2", "train.csv")
    upload_file_to_s3(curr_path / "val.csv", "pankaj-blip2", "val.csv")


def main():
    curr_path = Path(__file__)
    home_dir = curr_path.parent.parent

    with open(home_dir / "params.yaml", "r") as f:
        params = yaml.safe_load(f)["preprocess"]

    if not params["prepare_df"]:
        return

    train = download_file_from_s3("train.zip", "pankaj-blip2")
    valid = download_file_from_s3("valid.zip", "pankaj-blip2")

    train_df, val_df = prepare_df(home_dir, train, valid)

    save_files_to_s3(home_dir, train_df, val_df)


if __name__ == "__main__":
    main()
