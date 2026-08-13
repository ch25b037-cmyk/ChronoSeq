import argparse
from pathlib import Path

import torch

from chrono_models import EOS, SOS, IntentLSTM, Seq2SeqNormalizer, TagBiLSTM, tokenize


def sentence_tensor(sentence, token_to_idx):
    tokens = tokenize(sentence)
    ids = [token_to_idx.get(token, token_to_idx["<UNK>"]) for token in tokens]
    return tokens, torch.tensor([ids], dtype=torch.long), torch.tensor([len(ids)], dtype=torch.long)


def load_intent(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = IntentLSTM(len(ckpt["token_to_idx"]), ckpt["embedding_dim"], ckpt["hidden_dim"], len(ckpt["idx_to_intent"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["token_to_idx"], ckpt["idx_to_intent"]


def load_tags(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TagBiLSTM(len(ckpt["token_to_idx"]), ckpt["embedding_dim"], ckpt["hidden_dim"], len(ckpt["idx_to_tag"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["token_to_idx"], ckpt["idx_to_tag"]


def load_normalizer(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    args = ckpt.get("args", ckpt)
    model = Seq2SeqNormalizer(len(ckpt["token_to_idx"]), len(ckpt["idx_to_char"]), args.get("emb_dim", 128), args.get("hidden_dim", 128)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["token_to_idx"], ckpt["idx_to_char"]


def predict_intent(sentence, model, token_to_idx, idx_to_intent, device):
    _, src, lengths = sentence_tensor(sentence, token_to_idx)
    with torch.no_grad():
        pred = model(src.to(device), lengths.to(device)).argmax(dim=1).item()
    return idx_to_intent[pred]


def predict_tags(sentence, model, token_to_idx, idx_to_tag, device):
    tokens, src, lengths = sentence_tensor(sentence, token_to_idx)
    with torch.no_grad():
        pred_ids = model(src.to(device), lengths.to(device)).argmax(dim=-1).squeeze(0).tolist()
    return " ".join(idx_to_tag[idx] for idx in pred_ids[: len(tokens)])


def predict_canonical(sentence, model, token_to_idx, idx_to_char, device, max_len=20):
    _, src, lengths = sentence_tensor(sentence, token_to_idx)
    sos_idx, eos_idx = idx_to_char.index(SOS), idx_to_char.index(EOS)
    chars = []
    with torch.no_grad():
        hidden, cell = model.encode(src.to(device), lengths.to(device))
        token = torch.tensor([[sos_idx]], dtype=torch.long, device=device)
        for _ in range(max_len):
            out, (hidden, cell) = model.decoder(model.tgt_embedding(token), (hidden, cell))
            pred = model.fc_out(out[:, -1, :]).argmax(dim=-1).item()
            if pred == eos_idx:
                break
            chars.append(idx_to_char[pred])
            token = torch.tensor([[pred]], dtype=torch.long, device=device)
    return "".join(chars)


def predict(sentence, task1_path="task1_intent.pt", task2_path="task2_tags.pt", task3_path="task3_seq2seq_normalizer.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    intent_model, intent_vocab, idx_to_intent = load_intent(task1_path, device)
    tag_model, tag_vocab, idx_to_tag = load_tags(task2_path, device)
    norm_model, norm_vocab, idx_to_char = load_normalizer(task3_path, device)
    intent = predict_intent(sentence, intent_model, intent_vocab, idx_to_intent, device)
    tags = predict_tags(sentence, tag_model, tag_vocab, idx_to_tag, device)
    canonical = predict_canonical(sentence, norm_model, norm_vocab, idx_to_char, device)
    return f"{intent}|{tags}|{canonical}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sentence", nargs="+")
    parser.add_argument("--task1", default="models/task1_intent.pt")
    parser.add_argument("--task2", default="models/task2_tags.pt")
    parser.add_argument("--task3", default="models/task3_seq2seq_normalizer.pt")
    args = parser.parse_args()
    print(predict(" ".join(args.sentence), args.task1, args.task2, args.task3))


if __name__ == "__main__":
    main()
