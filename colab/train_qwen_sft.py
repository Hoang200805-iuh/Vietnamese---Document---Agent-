"""Fine-tune Qwen2.5-7B-Instruct cho trích xuất hoá đơn (OCR -> JSON) bằng QLoRA + Unsloth trên Colab T4.

    python colab/train_qwen_sft.py --out /content/drive/MyDrive/vn-docai/sft-run1
    python colab/train_qwen_sft.py --out ... --export-only        # chỉ xuất GGUF từ adapter đã train

Kỹ thuật:
  - QLoRA 4-bit NF4 (Unsloth: ít VRAM hơn, nhanh hơn ~2x so với HF thuần), LoRA trên MỌI lớp tuyến tính
    (q,k,v,o,gate,up,down) với rsLoRA (hệ số alpha/sqrt(r): ổn định hơn khi r lớn).
  - Loss chỉ trên câu trả lời JSON (train_on_responses_only): không tốn năng lực học lại prompt/OCR.
  - Prompt + chat template giống hệt lúc suy luận (SYSTEM_TEXT, Ollama dùng template Qwen2.5 gốc).
  - Tách val 5% từ dữ liệu SFT để theo dõi overfit; giữ checkpoint có eval_loss thấp nhất.
    Chọn mô hình cuối cùng trên tập DEV thật (qua Ollama), KHÔNG BAO GIỜ trên test.
  - Checkpoint ghi vào Drive -> Colab ngắt thì chạy lại, tự resume.
  - Xuất GGUF q4_k_m (cùng mức lượng tử với baseline qwen2.5:7b-instruct-q4_K_M -> so sánh công bằng).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sft.jsonl")
    ap.add_argument("--out", required=True, help="thư mục trên Drive: checkpoint, adapter, log")
    ap.add_argument("--base", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--neftune", type=float, default=0, help="NEFTune noise alpha (0 = tắt; thử 5)")
    ap.add_argument("--limit", type=int, help="chỉ dùng N mẫu (chạy thử)")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--gguf-dir", default="/content/gguf")
    a = ap.parse_args()

    from unsloth import FastLanguageModel, is_bfloat16_supported  # import trước transformers/trl
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    adapter = out / "adapter"

    if a.export_only:
        model, tok = FastLanguageModel.from_pretrained(str(adapter), max_seq_length=a.max_len, load_in_4bit=True)
        export(model, tok, a.gguf_dir)
        return

    model, tok = FastLanguageModel.from_pretrained(a.base, max_seq_length=a.max_len, load_in_4bit=True, dtype=None)
    tok = get_chat_template(tok, chat_template="qwen-2.5")
    model = FastLanguageModel.get_peft_model(
        model, r=a.r, lora_alpha=a.r, lora_dropout=0, bias="none", use_rslora=True,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=3407,
    )

    rows = [json.loads(l) for l in Path(a.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(3407)
    rng.shuffle(rows)
    rows = rows[: a.limit] if a.limit else rows
    texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows]
    lens = [len(tok(t).input_ids) for t in texts]
    keep = [i for i, n in enumerate(lens) if n <= a.max_len]
    print(f"{len(rows)} mẫu, token p50={sorted(lens)[len(lens) // 2]} max={max(lens)}; "
          f"bỏ {len(rows) - len(keep)} mẫu dài hơn {a.max_len}")
    n_val = max(20, int(len(keep) * a.val_frac))

    from datasets import Dataset
    ds = Dataset.from_dict({"text": [texts[i] for i in keep]})
    val, train = ds.select(range(n_val)), ds.select(range(n_val, len(ds)))

    from trl import SFTConfig, SFTTrainer
    steps_per_epoch = max(1, len(train) // (a.batch * a.accum))
    eval_every = max(20, steps_per_epoch // 4)
    cfg = SFTConfig(
        output_dir=str(out / "ckpt"), dataset_text_field="text", max_seq_length=a.max_len, packing=False,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
        per_device_eval_batch_size=a.batch, num_train_epochs=a.epochs, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.01, optim="adamw_8bit",
        fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
        logging_steps=5, eval_strategy="steps", eval_steps=eval_every, save_strategy="steps",
        save_steps=eval_every, save_total_limit=3, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, seed=3407, report_to="none",
        neftune_noise_alpha=a.neftune or None,
    )
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=train, eval_dataset=val, args=cfg)
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    ckpts = sorted((out / "ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    print(f"train {len(train)} | val {len(val)} | {steps_per_epoch} bước/epoch | eval mỗi {eval_every} bước"
          + (f" | resume từ {ckpts[-1].name}" if ckpts else ""))
    trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)

    model.save_pretrained(str(adapter))
    tok.save_pretrained(str(adapter))
    hist = trainer.state.log_history
    (out / "log_history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    print("best:", trainer.state.best_model_checkpoint, trainer.state.best_metric)
    export(model, tok, a.gguf_dir)


def export(model, tok, gguf_dir: str) -> None:
    """Gộp LoRA vào trọng số 16-bit rồi lượng tử GGUF q4_k_m (Unsloth tự build llama.cpp)."""
    model.save_pretrained_gguf(gguf_dir, tok, quantization_method="q4_k_m")
    print("GGUF:", sorted(str(p) for p in Path(gguf_dir).rglob("*.gguf")))


if __name__ == "__main__":
    main()
