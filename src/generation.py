from transformers import AutoModelForCausalLM, AutoTokenizer
from search import Search

MODEL_NAME = "Qwen/Qwen3-0.6B"
SYSTEM_PROMPT = "Answer the question using ONLY the provided context. Be concise."


def load_model():
    """Load the Qwen3-0.6B tokenizer and model.

    Returns:
        A tuple of (tokenizer, model).
    """
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    return tokenizer, model


def generate(tokenizer, model, question: str, chunk: str, max_new_tokens: int = 200) -> str:
    """Generate an answer grounded in the retrieved context.

    Args:
        tokenizer: The loaded tokenizer.
        model: The loaded model.
        question: The user's question.
        chunk: The retrieved context to ground the answer in.
        max_new_tokens: Maximum number of tokens to generate.

    Returns:
        The generated answer text (without the prompt).
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{chunk}\n\nQuestion: {question}"},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)

def extract_final_answer(generated_text: str) -> str:
    """Strip the reasoning block from Qwen3's output, keeping only the answer.

    Args:
        generated_text: The raw generated text, possibly containing a
            <think>...</think> reasoning block.

    Returns:
        The final answer text, with any reasoning block removed.
    """
    if "</think>" in generated_text:
        return generated_text.split("</think>")[-1].strip()
    return generated_text.strip()

if __name__ == "__main__":
    tokenizer, model = load_model()
    question = "Who are the sponsors of the vLLM community?"

    print("=== SEARCHER ===")
    searcher = Search()
    searcher.load()

    result = searcher.search(question, k=1)
    print("=== CHUNK RÉCUPÉRÉ ===")
    print(f"File: {result[0]['file_path']}")
    print(result[0]["content"])
    print()

    generated = generate(tokenizer, model, question, result[0]["content"], max_new_tokens=1000)
    generated = extract_final_answer(generated)
    print("=== RÉPONSE GÉNÉRÉE ===")
    print(generated)