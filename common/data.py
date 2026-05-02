import torch
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
from collections import Counter
import re


class SentimentDataset(Dataset):
    def __init__(self, texts, labels, vocab_size=10000, max_seq_length=128, vocab=None):
        self.texts = texts
        self.labels = labels
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        
        if vocab is None:
            self.vocab = self._build_vocab()
        else:
            self.vocab = vocab

    def _build_vocab(self):
        word_counts = Counter()
        for text in self.texts:
            tokens = self._tokenize(text)
            word_counts.update(tokens)
        
        most_common = word_counts.most_common(self.vocab_size - 2)
        vocab = {'<pad>': 0, '<unk>': 1}
        for idx, (word, _) in enumerate(most_common, start=2):
            vocab[word] = idx
        
        return vocab

    def _tokenize(self, text):
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        tokens = text.split()
        return tokens

    def _text_to_indices(self, text):
        tokens = self._tokenize(text)
        indices = []
        for token in tokens:
            if token in self.vocab:
                indices.append(self.vocab[token])
            else:
                indices.append(self.vocab['<unk>'])
        
        if len(indices) < self.max_seq_length:
            indices = indices + [self.vocab['<pad>']] * (self.max_seq_length - len(indices))
        else:
            indices = indices[:self.max_seq_length]
        
        return indices

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        indices = self._text_to_indices(text)
        
        return {
            'input_ids': torch.tensor(indices, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }

    def get_vocab(self):
        return self.vocab


def create_dataloaders(dataset, batch_size=32, shuffle=True):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader


def split_iid_data(dataset, num_clients):
    total_samples = len(dataset)
    indices = np.random.permutation(total_samples)
    samples_per_client = total_samples // num_clients
    
    client_data = []
    for i in range(num_clients):
        start_idx = i * samples_per_client
        end_idx = start_idx + samples_per_client if i < num_clients - 1 else total_samples
        client_indices = indices[start_idx:end_idx]
        client_subset = Subset(dataset, client_indices)
        client_data.append(client_subset)
    
    return client_data


def split_non_iid_data(dataset, num_clients, num_shards=200):
    total_samples = len(dataset)
    indices = np.random.permutation(total_samples)
    
    labels = [dataset[i]['label'].item() for i in indices]
    sorted_indices = [x for _, x in sorted(zip(labels, indices))]
    
    shards = np.array_split(sorted_indices, num_shards)
    
    client_data = []
    shards_per_client = num_shards // num_clients
    
    for i in range(num_clients):
        client_shards = []
        for j in range(shards_per_client):
            shard_idx = i * shards_per_client + j
            if shard_idx < len(shards):
                client_shards.extend(shards[shard_idx])
        
        client_subset = Subset(dataset, client_shards)
        client_data.append(client_subset)
    
    return client_data


def generate_sample_data(num_samples=1000, num_classes=3):
    texts = []
    labels = []
    
    positive_words = ['good', 'great', 'excellent', 'happy', 'love', 'wonderful', 'amazing', 'fantastic']
    negative_words = ['bad', 'terrible', 'awful', 'sad', 'hate', 'horrible', 'poor', 'disappointing']
    neutral_words = ['okay', 'fine', 'average', 'normal', 'standard', 'regular', 'common']
    
    for i in range(num_samples):
        label = np.random.randint(0, num_classes)
        labels.append(label)
        
        if label == 0:
            words = negative_words
        elif label == 1:
            words = neutral_words
        else:
            words = positive_words
        
        text_length = np.random.randint(5, 20)
        text = ' '.join([np.random.choice(words) for _ in range(text_length)])
        texts.append(text)
    
    return texts, labels


if __name__ == "__main__":
    texts, labels = generate_sample_data(100)
    dataset = SentimentDataset(texts, labels)
    print(f"Dataset size: {len(dataset)}")
    print(f"Vocab size: {len(dataset.vocab)}")
    
    sample = dataset[0]
    print(f"Sample input_ids shape: {sample['input_ids'].shape}")
    print(f"Sample label: {sample['label']}")
