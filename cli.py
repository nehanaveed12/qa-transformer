import argparse
from qa import load_qa_model, answer_question

def main():
    parser = argparse.ArgumentParser(description='QA CLI using Transformers (span extraction).')
    parser.add_argument('--model', type=str, default='distilbert-base-uncased-distilled-squad', help='Hugging Face model name or path')
    parser.add_argument('--context', type=str, required=True, help='Context/passage text')
    parser.add_argument('--question', type=str, required=True, help='Question')
    parser.add_argument('--max_answer_len', type=int, default=64, help='Max answer tokens')
    args = parser.parse_args()

    tokenizer, model = load_qa_model(args.model)
    result = answer_question(tokenizer, model, args.context, args.question, max_answer_len=args.max_answer_len)
    print('Answer:', result['answer'])
    print('Confidence (heuristic):', f"{result['confidence']:.4f}")

if __name__ == '__main__':
    main()
