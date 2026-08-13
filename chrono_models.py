import json

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_packed_sequence, pack_padded_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset


PAD = "<PAD>"
UNK = "<UNK>"
SOS = "<SOS>"
EOS = "<EOS>"
PAD_IDX = 0
UNK_IDX = 1


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(sentence):
    return sentence.lower().split()


def build_token_vocab(examples):
    token_to_idx = {PAD: PAD_IDX, UNK: UNK_IDX}
    for example in examples:
        for token in example["tokens"]:
            token = token.lower()
            if token not in token_to_idx:
                token_to_idx[token] = len(token_to_idx)
    return token_to_idx


def build_intent_vocab(examples):
    intent_to_idx = {intent: idx for idx, intent in enumerate(sorted({ex["intent"] for ex in examples}))}
    return intent_to_idx, {idx: intent for intent, idx in intent_to_idx.items()}


def build_tag_vocab(examples):
    tag_to_idx = {PAD: PAD_IDX}
    for example in examples:
        for tag in example["tags"]:
            if tag not in tag_to_idx:
                tag_to_idx[tag] = len(tag_to_idx)
    return tag_to_idx, {idx: tag for tag, idx in tag_to_idx.items()}


class IntentDataset(Dataset):
    def __init__(self, examples, token_to_idx, intent_to_idx):
        self.examples = examples
        self.token_to_idx = token_to_idx
        self.intent_to_idx = intent_to_idx

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        src = [self.token_to_idx.get(token.lower(), UNK_IDX) for token in example["tokens"]]
        label = self.intent_to_idx[example["intent"]]
        return torch.tensor(src), torch.tensor(label)


def intent_collate(batch):
    src, labels = zip(*batch)
    lengths = torch.tensor([len(item) for item in src], dtype=torch.long)
    src = pad_sequence(src, batch_first=True, padding_value=PAD_IDX)
    return src.long(), lengths, torch.stack(labels).long()


class TagDataset(Dataset):
    def __init__(self, examples, token_to_idx, tag_to_idx):
        self.examples = examples
        self.token_to_idx = token_to_idx
        self.tag_to_idx = tag_to_idx

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        src = [self.token_to_idx.get(token.lower(), UNK_IDX) for token in example["tokens"]]
        tags = [self.tag_to_idx[tag] for tag in example["tags"]]
        return torch.tensor(src), torch.tensor(tags)


def tag_collate(batch):
    src, tags = zip(*batch)
    lengths = torch.tensor([len(item) for item in src], dtype=torch.long)
    src = pad_sequence(src, batch_first=True, padding_value=PAD_IDX)
    tags = pad_sequence(tags, batch_first=True, padding_value=PAD_IDX)
    return src.long(), lengths, tags.long()


class IntentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(hidden[-1])


class TagBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(packed_output, batch_first=True)
        return self.classifier(output)


class Seq2SeqNormalizer(nn.Module):
    def __init__(self, input_vocab_size, output_vocab_size, emb_dim, hidden_dim, encoder_bidirectional=True):
        super().__init__()
        encoder_dirs = 2 if encoder_bidirectional else 1
        self.encoder_bidirectional = encoder_bidirectional
        self.src_embedding = nn.Embedding(input_vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.tgt_embedding = nn.Embedding(output_vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.encoder = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=encoder_bidirectional)
        self.decoder = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        self.hidden_bridge = nn.Linear(hidden_dim * encoder_dirs, hidden_dim)
        self.cell_bridge = nn.Linear(hidden_dim * encoder_dirs, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_vocab_size)

    def _decoder_initial_state(self, hidden, cell):
        if self.encoder_bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
            cell = torch.cat((cell[-2], cell[-1]), dim=1)
        else:
            hidden = hidden[-1]
            cell = cell[-1]
        return torch.tanh(self.hidden_bridge(hidden)).unsqueeze(0), torch.tanh(self.cell_bridge(cell)).unsqueeze(0)

    def encode(self, src, lengths):
        embedded = self.src_embedding(src)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, cell) = self.encoder(packed)
        return self._decoder_initial_state(hidden, cell)
