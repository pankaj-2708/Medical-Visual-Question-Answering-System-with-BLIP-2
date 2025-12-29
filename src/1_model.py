import yaml
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch.optim import AdamW
from pathlib import Path
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from huggingface_hub import notebook_login

smooth = SmoothingFunction().method1
torch.manual_seed(42)

epochs = 5
checkpoint = "Salesforce/blip2-opt-2.7b"
IMAGE_SIZE = (224, 224)
batch_size = 16
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = None

notebook_login()


def push_to_hub(processor, model):
    model.push_to_hub("blip-2-fine-tuned")
    processor.push_to_hub("blip-2-fine-tuned")


def calculate_bleu_util(references, candidates):

    bleu_1 = corpus_bleu(
        references, candidates, weights=(1, 0, 0, 0), smoothing_function=smooth
    )

    bleu_4 = corpus_bleu(
        references,
        candidates,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=smooth,
    )
    return bleu_1, bleu_4


def calculate_bleu(model, data_loader):
    model.eval()
    bleu_1 = 0
    bleu_4 = 0
    prediction = []
    references = []
    for a in tqdm(data_loader):
        inp = {k: v.to(device) for k, v in a["input"].items()}
        labels = a["labels"]["input_ids"].to(device)

        with torch.no_grad():
            generated_ids = model.generate(**inp)

        pred_texts = processor.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )
        labels[labels == -100] = processor.tokenizer.pad_token_id

        ref_texts = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)

        ref_texts = [[i.split()] for i in ref_texts]
        pred_texts = [i.split("Answer:")[1].split() for i in pred_texts]
        references += ref_texts
        prediction += pred_texts

    a, b = calculate_bleu_util(references, prediction)
    bleu_4 += b
    bleu_1 += a

    return bleu_1 / len(data_loader), bleu_4 / len(data_loader)


def load_preprocessor_tokenizer_model(checkpoint):
    return Blip2Processor.from_pretrained(
        checkpoint
    ), Blip2ForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float16, device_map="auto"
    )


class CustomDataset(Dataset):
    def __init__(self, df, image_processor):
        self.df = df
        self.processor = image_processor

    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, idx):
        question = self.df["question"].values[idx]
        answer = self.df["answer"].values[idx]
        question_inp = f"Question: {question} Answer:"

        dct = {
            "img": self.df["image"].values[idx],
            "question": question_inp,
            "answer": answer,
        }
        return dct


def customCollator(batched_input):
    images = [preprocess_image(x["img"]) for x in batched_input]
    questions = [x["question"] for x in batched_input]
    answers = [x["answer"] for x in batched_input]

    # encoder inputs (image + question)
    inputs = processor(images=images, text=questions, padding=True, return_tensors="pt")

    # decoder labels (text ONLY)
    labels = processor.tokenizer(
        answers, padding=True, truncation=True, return_tensors="pt"
    )

    # ignore padding in loss
    labels["input_ids"][labels["input_ids"] == processor.tokenizer.pad_token_id] = -100

    return {"input": inputs, "labels": labels}


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    return image


def main():
    global processor
    curr_path = Path(__file__)
    home_dir = curr_path.parent.parent

    with open(home_dir / "params.yaml", "r") as f:
        params = yaml.safe_load(f)["model"]

    if not params["train"]:
        return

    processor, model = load_preprocessor_tokenizer_model(checkpoint)

    # freezing vision model and llm
    for param in model.parameters():
        param.requires_grad = False

    for param in model.qformer.parameters():
        param.requires_grad = True

    train_df = pd.read_csv(home_dir / "train.csv")
    val_df = pd.read_csv(home_dir / "val.csv")

    train_df["image"] = train_df["image"].apply(
        lambda x: home_dir / f"ImageClef-2019-VQA-Med-Training/Train_images/{x}"
    )
    val_df["image"] = val_df["image"].apply(
        lambda x: home_dir / f"ImageClef-2019-VQA-Med-Validation/Val_images/{x}"
    )

    train_ds = CustomDataset(train_df, processor)
    val_ds = CustomDataset(val_df, processor)

    train_data_loader = DataLoader(
        train_ds, collate_fn=customCollator, batch_size=batch_size
    )
    val_data_loader = DataLoader(
        val_ds, collate_fn=customCollator, batch_size=batch_size
    )

    model = model.to(device)
    optimizer = AdamW(model.qformer.parameters(), lr=1e-5)
    before_bleu_1, before_bleu_4 = calculate_bleu(model, val_data_loader)
    print(
        f"Before fine tunning bleu score : Bleu_1={before_bleu_1} Bleu_4={before_bleu_4}"
    )

    model.train()

    for epoch in range(epochs):
        tot_loss = 0.0
        tot_correct = 0
        tot_tokens = 0

        for batch in tqdm(train_data_loader):
            optimizer.zero_grad()

            inputs = {k: v.to(device) for k, v in batch["input"].items()}
            labels = batch["labels"]["input_ids"].to(device)

            output = model(**inputs, labels=labels, use_cache=False)

            loss = output.loss
            loss.backward()

            # it clips norm greater than given value(here 1.0) by max_norm/l2_norm_of_
            torch.nn.utils.clip_grad_norm_(model.qformer.parameters(), 1.0)
            optimizer.step()

            tot_loss += loss.item()

        avg_loss = tot_loss / len(train_data_loader)

        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} ")

        after_bleu_1, after_bleu_4 = calculate_bleu(model, val_data_loader)
        print(
            f"After fine tunning bleu score : Bleu_1={after_bleu_1} Bleu_4={after_bleu_4}"
        )

        model.save_pretrained(home_dir / "models")


if __name__ == "__main__":
    main()
