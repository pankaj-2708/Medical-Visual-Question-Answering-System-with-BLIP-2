from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import JSONResponse
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from typing import List
from fastapi.middleware.cors import CORSMiddleware
import boto3
import torch
from PIL import Image
from io import BytesIO

app = FastAPI()
checkpoint = "Pankaj121212/blip-2-fine-tuned"
id = 1

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

s3 = boto3.client("s3")


def load_model_processor(checkpoint):
    processor, model = Blip2Processor.from_pretrained(
        checkpoint
    ), Blip2ForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16
    )
    return processor, model


processor, model = load_model_processor(checkpoint)


def upload_file_to_s3(file_name, content, content_type, bucket="pankaj-blip2"):
    s3.put_object(Bucket=bucket, Key=file_name, Body=content, ContentType=content_type)
    print(file_name, "uploaded sucessfully to s3")


def retrieve_file(id, bucket="pankaj-blip2"):
    return s3.get_object(Bucket=bucket, Key=f"images_{id}.png")["Body"].read()


@app.post("/upload_image")
async def post_image(files: List[UploadFile] = File(...)):
    global id
    try:
        file = files[0]
        content = await file.read()
        upload_file_to_s3(f"images_{id}.png", content, file.content_type)
        id += 1
        return JSONResponse(content={"id": id - 1}, status_code=200)
    except Exception as E:
        print(E)
        return JSONResponse(content="Unable to upload file to s3", status_code=500)


@app.get("/process_question")
def generate_answer(question: str = Query(...), id: int = Query(...)):
    try:
        input_question = f"Question: {question} Answer:"
        img = Image.open(BytesIO(retrieve_file(id)))

        inp = processor(images=img, text=input_question, return_tensors="pt")

        out = model.generate(**inp)
        # print(out)
        # print(out.shape)
        out = processor.tokenizer.decode(out[0], skip_special_tokens=True)

        return JSONResponse(content={"output": out}, status_code=200)

    except Exception as E:
        print(E)
        return JSONResponse(content="an error occured", status_code=500)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app=app, port=8000)
