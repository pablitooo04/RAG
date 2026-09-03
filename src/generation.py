from transformers import AutoModelForCausalLM, AutoTokenizer


class Generator:
    """Generate context-grounded answers using Qwen3-0.6B."""

    SYSTEM_PROMPT = (
        "Answer the question using ONLY the provided context. "
        "Be concise and self-contained. "
        "Do not mention file paths, 'Source', or any reference markers in your answer — "
        "just answer the question naturally using the information given."
    )

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B") -> None:
        """Load the tokenizer and model.

        Args:
            model_name: The HuggingFace model identifier to load.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

    def _build_context(self, sources: list[dict]) -> str:
        """Format multiple retrieved sources into a single context block.

        Args:
            sources: List of retrieved source dicts.

        Returns:
            A formatted string listing each source and its content.
        """

        parts = []
        for i, s in enumerate(sources, start=1):
            parts.append(f"[Source: {s['file_path']}]\n{s['content']}")
        return "\n\n".join(parts)


    def answer(self, question: str, sources: list[dict], max_new_tokens: int = 1000) -> str:
        """Generate an answer to a question grounded in retrieved sources.

        Args:
            question: The user's question.
            sources: List of retrieved source dicts.
            max_new_tokens: Maximum number of tokens to generate.

        Returns:
            The generated answer text, with sources appended programmatically.
        """
        context = self._build_context(sources)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        inputs = self.tokenizer(text, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        source_list = ", ".join(s["file_path"] for s in sources)
        return f"{answer}\n\nSource(s): {source_list}"
