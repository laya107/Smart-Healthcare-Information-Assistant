import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

MODEL_NAME = "google/flan-t5-base"


def load_llm():

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("Loading language model...")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    model = model.to("cpu")
    model.eval()

    return tokenizer, model


def generate_answer(prompt, tokenizer, model):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
num_beams=4,
do_sample=False,
repetition_penalty=1.1
        )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer


if __name__ == "__main__":

    tokenizer, model = load_llm()

    print("\nLanguage model loaded successfully!")

    prompt = """
    Answer the question using only the context.

    Context:
    Pneumonia is an infection in one or both lungs.

    Question:
    What is pneumonia?

    Answer:
    """

    answer = generate_answer(
        prompt,
        tokenizer,
        model
    )

    print("\nLLM Verification")
    print("----------------")
    print("Model:", MODEL_NAME)
    print("Device: CPU")
    print("Question: What is pneumonia?")
    print("Generated answer:", answer)

    print("\nLLM testing completed successfully!")