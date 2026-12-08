"""
SETU — Unsloth Fine-Tuning Pipeline for Cloud T4 GPU
===================================================
Fine-tunes a fast 3B Small Language Model (Qwen2.5-3B-Instruct) using Unsloth Core
with QLoRA (4-bit) on a single consumer / cloud GPU (e.g., NVIDIA T4 / 16GB VRAM).

Purpose in SETU:
  - English -> Authentic Indian Sign Language (ISL) Gloss Sequences (SOV Grammar & Topic-Comment)
  - Continuous ISL Gloss Streams -> Fluent Spoken English Sentences

Memory Budget on NVIDIA T4 (15.3 GB VRAM):
  - Base 4-bit weights: ~2.0 GB
  - LoRA adapters (r=16, alpha=16) on all 7 linear projections: ~120 MB
  - Activations & 8-bit AdamW optimizer: ~2.8 GB
  - Peak VRAM during training: ~5.1 GB (Leaves >10 GB headroom, 0% OOM risk)
"""

import os
import sys

# CRITICAL UNSLOTH RULE: import unsloth before transformers, trl, or peft
import unsloth
from unsloth import FastLanguageModel
import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import get_chat_template, train_on_responses_only

# ---------------------------------------------------------------------------
# 1. Authentic ISL Bilingual Seed Training Corpus
# ---------------------------------------------------------------------------
# In authentic Indian Sign Language:
# - Word order follows Subject-Object-Verb (SOV) or Topic-Comment
# - Question words (WHAT, WHERE, WHO, WHY, WHEN, HOW) move to the end
# - English copula (is, am, are, was, were) and articles (a, an, the) are omitted
# - Facial expressions and directional spatial markers accompany glosses

ISL_CORPUS = [
    # Basic Greetings & Social
    ("Hello, how are you?", "HELLO HOW_ARE_YOU"),
    ("Good morning, nice to meet you.", "GOOD_MORNING FRIEND HAPPY"),
    ("Good evening everyone.", "GOOD_EVENING ALL"),
    ("Good night, see you tomorrow.", "GOOD_NIGHT TOMORROW MEET"),
    ("Thank you very much for your help.", "HELP FOR THANK_YOU"),
    ("You are welcome.", "WELCOME"),
    ("Excuse me, please listen.", "EXCUSE_ME LISTEN PLEASE"),
    ("What is your name?", "YOU NAME WHAT"),
    ("My name is Rahul.", "MY NAME RAHUL"),
    ("Where do you live?", "YOU LIVE WHERE"),
    ("I live in Delhi.", "ME DELHI LIVE"),
    ("How old are you?", "YOUR AGE WHAT"),

    # Emergency, Medical & Healthcare
    ("Where is the hospital?", "HOSPITAL WHERE"),
    ("Where is the doctor?", "DOCTOR WHERE"),
    ("Please call an ambulance immediately.", "AMBULANCE CALL FAST PLEASE"),
    ("I have severe stomach pain.", "ME STOMACH PAIN SEVERE"),
    ("I have a headache.", "ME HEAD PAIN"),
    ("I have high fever.", "ME FEVER HIGH"),
    ("I need medicine.", "MEDICINE WANT ME"),
    ("Can you help me please?", "HELP ME PLEASE"),
    ("I am feeling dizzy and weak.", "ME DIZZY WEAK FEEL"),
    ("Where is the pharmacy?", "MEDICINE SHOP WHERE"),
    ("Call police right now.", "POLICE CALL NOW"),

    # Food, Water & Daily Needs
    ("I need water.", "WATER WANT ME"),
    ("Please give me drinking water.", "WATER DRINK GIVE PLEASE"),
    ("I am hungry, I want food.", "ME HUNGRY FOOD WANT"),
    ("What time will breakfast be served?", "BREAKFAST TIME WHAT"),
    ("The food is very tasty.", "FOOD TASTY VERY"),
    ("Do you want tea or coffee?", "TEA COFFEE WHICH WANT"),
    ("I do not eat non-vegetarian food.", "NON_VEG ME NOT EAT"),

    # Direction & Navigation
    ("Where is the railway station?", "TRAIN STATION WHERE"),
    ("Where is the bus stop?", "BUS STOP WHERE"),
    ("Where is the bathroom / washroom?", "TOILET WHERE"),
    ("Turn left at the traffic signal.", "SIGNAL LEFT TURN"),
    ("Turn right and walk straight.", "RIGHT TURN STRAIGHT GO"),
    ("How far is the airport?", "AIRPORT DISTANCE HOW_MUCH"),
    ("Where is the entrance?", "DOOR ENTER WHERE"),
    ("Where is the exit?", "EXIT WHERE"),

    # Family & Relationships
    ("This is my mother and father.", "THIS MY MOTHER FATHER"),
    ("Do you have brothers and sisters?", "BROTHER SISTER YOU HAVE"),
    ("I love my family.", "MY FAMILY ME LOVE"),
    ("My friend is coming today.", "MY FRIEND TODAY COME"),

    # Education, Work & Communication
    ("Where is the school?", "SCHOOL WHERE"),
    ("I am studying computer science.", "COMPUTER STUDY ME"),
    ("I cannot hear, I use Indian Sign Language.", "HEARING NO ME ISL SIGN USE"),
    ("Please sign slowly.", "SIGN SLOW PLEASE"),
    ("Please write it down on paper.", "PAPER WRITE PLEASE"),
    ("Do you understand sign language?", "SIGN LANGUAGE YOU UNDERSTAND"),
    ("I am learning Indian Sign Language.", "ISL ME LEARN"),
    ("What time is the meeting?", "MEETING TIME WHAT"),
    ("What is the date today?", "TODAY DATE WHAT"),
    ("What is the time right now?", "TIME WHAT"),

    # Emotions, Requests & Feedback
    ("I am very happy today.", "TODAY ME VERY HAPPY"),
    ("I am sad and worried.", "ME SAD WORRY"),
    ("I am tired, I need rest.", "ME TIRED REST WANT"),
    ("Please wait five minutes.", "FIVE MINUTE WAIT PLEASE"),
    ("Yes, I agree with you.", "YES AGREE"),
    ("No, I disagree.", "NO DISAGREE"),
    ("I do not know.", "ME NOT_KNOW"),
    ("Please repeat that again.", "AGAIN REPEAT PLEASE"),
    ("All the best for your exam.", "EXAM BEST OF LUCK"),
    ("Congratulations on your success.", "CONGRATULATIONS HAPPY"),
]


def create_training_dataset(tokenizer):
    """Formats bilingual pairs into Qwen/Llama chat template messages."""
    records = []

    system_prompt = (
        "You are SETU's bilingual Indian Sign Language (ISL) translator. "
        "When given an English sentence, output the authentic ISL gloss sequence "
        "using Subject-Object-Verb (SOV) order, omitting English copula/articles, "
        "and placing interrogatives at the end."
    )

    for eng, isl in ISL_CORPUS:
        # Direction 1: English -> ISL Gloss
        conv_eng_to_isl = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Translate English to ISL Gloss:\n{eng}"},
            {"role": "assistant", "content": isl},
        ]
        records.append({"messages": conv_eng_to_isl})

        # Direction 2: ISL Gloss -> Natural English
        conv_isl_to_eng = [
            {"role": "system", "content": "You are SETU's sign-to-text interpreter. Translate ISL gloss sequences into fluent English."},
            {"role": "user", "content": f"Translate ISL Gloss to English:\n{isl}"},
            {"role": "assistant", "content": eng},
        ]
        records.append({"messages": conv_isl_to_eng})

    # Render formatted chat templates
    texts = [
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        for r in records
    ]
    return Dataset.from_dict({"text": texts})


def run_training():
    max_seq_length = 512
    model_name = "unsloth/Qwen2.5-3B-Instruct"

    print("=" * 70)
    print("SETU — Unsloth Fine-Tuning Pipeline on Cloud T4 GPU")
    print(f"Base Model: {model_name} (QLoRA 4-bit)")
    print(f"Max Sequence Length: {max_seq_length}")
    print("=" * 70)

    # 1. Load model with Unsloth 4-bit kernels
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,  # Auto-selects float16 for T4 or bfloat16 if supported
    )

    # 2. Attach LoRA adapters to all 7 linear projections
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,  # Unsloth fast-path requires 0.0 dropout
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    # 3. Setup Chat Template
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
    dataset = create_training_dataset(tokenizer)

    print(f"\n[Dataset] Prepared {len(dataset)} bilingual translation samples.")
    print("\n[Sample Chat Template Formatted]:")
    print(dataset[0]["text"][:280] + "...\n")

    # 4. Configure SFTTrainer
    output_dir = "setu_isl_qwen_checkpoints"
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=SFTConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,  # Effective batch size = 8
            warmup_steps=10,
            max_steps=120,
            learning_rate=2e-4,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=output_dir,
            report_to="none",
        ),
    )

    # 5. Mask prompt so loss is computed ONLY on assistant responses
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    # 6. Train
    print("\n[Training] Starting Unsloth training loop on GPU...")
    trainer_stats = trainer.train()
    print(f"[Training Complete] Runtime: {trainer_stats.metrics.get('train_runtime', 0):.2f}s")

    # 7. Verification Test Inference
    print("\n" + "=" * 50)
    print("Testing Model Inference on Unseen Sample:")
    FastLanguageModel.for_inference(model)

    test_input = [
        {"role": "system", "content": "You are SETU's bilingual Indian Sign Language (ISL) translator."},
        {"role": "user", "content": "Translate English to ISL Gloss:\nCan you call a doctor for me please?"},
    ]
    inputs = tokenizer.apply_chat_template(
        test_input,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda")

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=64,
        use_cache=True,
        temperature=0.1,
    )
    result = tokenizer.batch_decode(outputs)
    print(result[0])
    print("=" * 50)

    # 8. Export to GGUF (Ready for local Ollama / llama.cpp / SETU FastAPI)
    export_dir = "setu_isl_qwen_3b_gguf"
    print(f"\n[Export] Saving 4-bit GGUF model to {export_dir}...")
    try:
        model.save_pretrained_gguf(export_dir, tokenizer, quantization_method="q4_k_m")
        print(f"[Export] Successfully generated GGUF at {export_dir}!")
    except Exception as e:
        print(f"[Note] GGUF compile step: {e}. Saving LoRA adapter instead...")
        model.save_pretrained_merged("setu_isl_lora", tokenizer, save_method="lora")


if __name__ == "__main__":
    run_training()
