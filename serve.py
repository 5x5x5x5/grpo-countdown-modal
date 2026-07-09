"""Serve the GRPO-trained Countdown model as a Modal web endpoint.

POST numbers and a target; the model proposes an expression and the server
verifies it with the same safe AST evaluator used for the training reward.

Usage:
    modal deploy serve.py

    curl -X POST <printed-url> \
      -H "Content-Type: application/json" \
      -d '{"numbers": [3, 7, 9], "target": 20}'
"""

import modal
from pydantic import BaseModel

from countdown import SYSTEM_PROMPT, extract_answer, numbers_in_expr, safe_eval

VOL_PATH = "/vol"
MODEL_DIR = f"{VOL_PATH}/grpo_model"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch>=2.1.0",
        "transformers>=4.45.0",
        "accelerate>=0.34.0",
        "fastapi[standard]",
    )
    .add_local_python_source("countdown")
)

app = modal.App("grpo-countdown-serve", image=image)
vol = modal.Volume.from_name("grpo-countdown", create_if_missing=True)


class SolveRequest(BaseModel):
    numbers: list[int]
    target: int


# scaledown_window=300: container scales to zero after 5 idle minutes, so it
# costs nothing when nobody is playing with it
@app.cls(gpu="T4", volumes={VOL_PATH: vol}, scaledown_window=300)
class Solver:
    @modal.enter()
    def load(self) -> None:
        from pathlib import Path

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not Path(MODEL_DIR).exists():
            raise RuntimeError(
                f"No trained model at {MODEL_DIR} — run `modal run app.py` first."
            )
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.float16, device_map="auto"
        )
        self.model.eval()

    @modal.fastapi_endpoint(method="POST", docs=True)
    def solve(self, request: SolveRequest) -> dict:
        import torch

        text = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Numbers: {request.numbers}. Target: {request.target}.",
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(
            out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        ).strip()

        expr = extract_answer(raw)
        value = safe_eval(expr) if expr else None
        correct = bool(
            expr
            and sorted(request.numbers) == numbers_in_expr(expr)
            and value is not None
            and abs(value - request.target) < 1e-6
        )
        return {
            "expression": expr,
            "value": value,
            "correct": correct,
            "raw_output": raw,
        }
