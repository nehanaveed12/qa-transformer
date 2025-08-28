from typing import Dict, Tuple, List
import re
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch

AVAILABLE_MODELS = {
    "DistilBERT (fast/baseline)": "distilbert-base-uncased-distilled-squad",
    "BERT-Large (higher accuracy)": "bert-large-uncased-whole-word-masking-finetuned-squad",
    "RoBERTa Base (SQuAD2)": "deepset/roberta-base-squad2",
}

def load_qa_model(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name_or_path)
    return tokenizer, model

def answer_question(tokenizer, model, context: str, question: str, max_answer_len: int = 64) -> Dict:
    inputs = tokenizer.encode_plus(
        question,
        context,
        add_special_tokens=True,
        return_tensors='pt',
        truncation=True,
        max_length=512
    )
    with torch.no_grad():
        outputs = model(**inputs)
        start_scores = outputs.start_logits
        end_scores = outputs.end_logits
        # Pick the best start/end
        start_idx = torch.argmax(start_scores)
        end_idx = torch.argmax(end_scores)
        if end_idx < start_idx:
            # fallback: force end >= start
            end_idx = start_idx

        # constrain maximum answer length
        if (end_idx - start_idx + 1) > max_answer_len:
            end_idx = start_idx + max_answer_len - 1

    all_tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    answer_tokens = all_tokens[start_idx:end_idx+1]
    # Convert WordPiece tokens back to string
    answer = tokenizer.convert_tokens_to_string(answer_tokens)

    # Compute confidence heuristic: softmax of best span start+end
    start_prob = torch.softmax(start_scores, dim=-1)[0, start_idx].item()
    end_prob = torch.softmax(end_scores, dim=-1)[0, end_idx].item()
    conf = (start_prob * end_prob) ** 0.5

    # Find character indices in original context for highlighting
    # Use tokenizer to map token positions to char positions
    offset_mapping = tokenizer(
        question, context, return_offsets_mapping=True, truncation=True, max_length=512
    )['offset_mapping']

    # Locate answer char span within context offsets (skip question+specials)
    # This logic walks through offset_mapping and picks the slice for our indices.
    char_start = char_end = None
    # Note: input_ids layout: [CLS] question [SEP] context [SEP]
    # offset_mapping aligns with that. We match token indices for the picked span.
    for idx in range(len(offset_mapping)):
        if idx == start_idx:
            char_start = offset_mapping[idx][0]
        if idx == end_idx:
            char_end = offset_mapping[idx][1]
            break

    return {
        "answer": answer.strip(),
        "start_token": int(start_idx),
        "end_token": int(end_idx),
        "confidence": float(conf),
        "char_start": int(char_start) if char_start is not None else None,
        "char_end": int(char_end) if char_end is not None else None,
    }

# --- SQuAD-style normalization and metrics ---
def normalize_text(s: str) -> str:
    import string
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    gt_tokens = normalize_text(ground_truth).split()
    if len(pred_tokens) == 0 and len(gt_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return 0.0
    common = {}
    for t in pred_tokens:
        common[t] = min(pred_tokens.count(t), gt_tokens.count(t))
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)

def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_text(prediction) == normalize_text(ground_truth)

def metric_max_over_ground_truths(metric_fn, prediction: str, ground_truths: List[str]) -> float:
    return max(metric_fn(prediction, gt) for gt in ground_truths)
