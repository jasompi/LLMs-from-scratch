import mlx.core as mx
import mlx.data as mdx
import numpy as np
import tiktoken
from typing import Iterator, Tuple, Optional, Dict, Any
from abc import ABC, abstractmethod

class MLXDataSet(ABC):
    """Abstract base class for MLX datasets with integrated mlx.data features."""
    
    def __init__(self):
        self._buffer = None
    
    @abstractmethod
    def __getitem__(self, index: int) -> Tuple[mx.array, mx.array]:
        """Get item at index."""
        pass
    
    @abstractmethod
    def __len__(self) -> int:
        """Return dataset length."""
        pass
    
    @abstractmethod
    def _load_data(self) -> mdx.Buffer:
        """Load data as iterator for streaming. Should yield dicts with 'input' and 'label' keys."""
        pass
    
    @property
    def buffer(self) -> mdx.Buffer:
        """Return the MLX data buffer created during initialization."""
        if self._buffer is None:
            self._buffer = self._load_data()
        return self._buffer
    
class MLXDataLoader:
    def __init__(self, dataset: MLXDataSet, input_key: str = "input", target_key: str = "label", batch_size: int = 1, shuffle: bool = False, 
                 drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.input_key = input_key
        self.target_key = target_key
    
    def __iter__(self) -> Iterator[Tuple[mx.array, mx.array]]:
        # Use the dataset's buffer for efficient streaming and batching
        buffer = self.dataset.buffer.shuffle() if self.shuffle else self.dataset.buffer
        stream = buffer.to_stream().batch(self.batch_size)
        for batch in stream:
            if self.drop_last and batch[self.input_key].shape[0] < self.batch_size:
                break
            yield mx.array(batch[self.input_key]), mx.array(batch[self.target_key])
    
    def __len__(self) -> int:
        """Return number of batches."""
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        else:
            return (len(self.dataset) + self.batch_size - 1) // self.batch_size

# Updated SpamDatasetMLX to inherit from MLXDataSet

PAD_TOKEN_ID = 50256  # GPT-2's padding token ID

class SpamDataset(MLXDataSet):
    def __init__(self, csv_file, tokenizer: tiktoken.Encoding, max_length: Optional[int] = None, pad_token_id: int = PAD_TOKEN_ID):
        super().__init__()
        import pandas as pd
        self.data = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.pad_token_id = pad_token_id
        
        # Pre-tokenize texts
        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]
        ]
        
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [
                encoded_text[:self.max_length]
                for encoded_text in self.encoded_texts
            ]
        
        # Pad sequences
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]
        
        # Store labels
        self.labels = self.data["Label"].values
            
    def __getitem__(self, index):
        encoded = mx.array(self.encoded_texts[index])
        label = mx.array(self.data.iloc[index]["Label"])
        return encoded, label
    
    def __len__(self):
        return len(self.data)
    
    def _load_data(self) -> mdx.Buffer:
        """Load data as iterator for mlx.data streaming."""
        # Create buffer once during initialization
        data_items = [
            {"input": mx.array(encoded_text, dtype=mx.int32), "label": mx.array(label, dtype=mx.int8), "text": text.encode('utf-8')}
            for encoded_text, label, text in zip(self.encoded_texts, self.labels, self.data["Text"].values)
        ]
        return mdx.buffer_from_vector(data_items)
    
    def _longest_encoded_length(self):
        return max(len(encoded_text) for encoded_text in self.encoded_texts)

if __name__ == "__main__":

    tokenizer = tiktoken.get_encoding("gpt2")

    train_dataset = SpamDataset(
        csv_file="validation.csv",
        max_length=None,
        tokenizer=tokenizer
    )

    print(train_dataset.max_length)
    
    def decode_text(token_list: list[int]) -> bytes:
        """Helper function to decode tokens to text"""
        return tokenizer.decode(token_list[:token_list.index(PAD_TOKEN_ID)]
                                if PAD_TOKEN_ID in token_list else token_list).encode(encoding='utf-8')
    
    s = train_dataset.buffer.key_transform("input", lambda x: len(decode_text(x.tolist())), "length").to_stream()
    for i in range(5):
        sample = next(s)
        print(f"label: {sample['label']}, length: {sample['length']}, text: {sample['text'].tobytes().decode('utf-8')}")
    print(train_dataset.max_length)
    
    batch_size = 8

    # --- Combined Test for Length and Shape Validation ---
    print("\n--- Combined Test for Length and Shape Validation ---")

    # Case 1: drop_last=False
    print("\nTesting with drop_last=False...")
    dataloader_drop_false = MLXDataLoader(train_dataset, target_key="label", batch_size=batch_size, shuffle=False, drop_last=False)
    num_batches_from_len = len(dataloader_drop_false)
    print(f"Dataset size: {len(train_dataset)}, Batch size: {batch_size}")
    print(f"len(dataloader) reports {num_batches_from_len} batches.")

    first_batch_shape = None
    all_same_shape_except_last = True
    num_batches_from_iter = 0
    for i, (input_batch, target_batch) in enumerate(dataloader_drop_false):
        num_batches_from_iter += 1
        assert isinstance(input_batch, mx.array), f"Input batch is {type(input_batch)}, expected mx.array"
        assert isinstance(target_batch, mx.array), f"Target batch is {type(target_batch)}, expected mx.array"
        current_shape = input_batch.shape
        if i == 0:
            first_batch_shape = current_shape
        elif i < num_batches_from_len - 1 and current_shape != first_batch_shape:
            all_same_shape_except_last = False
            print(f"❌ ERROR: Batch {i} has shape {current_shape}, expected {first_batch_shape}")
            break

    print(f"Iterating through dataloader yields {num_batches_from_iter} batches.")
    assert num_batches_from_len == num_batches_from_iter, "Mismatch in batch count for drop_last=False"
    if all_same_shape_except_last:
        print("✅ All batches (except possibly the last) have the same shape and batch count is verified.")

    # Case 2: drop_last=True
    print("\nTesting with drop_last=True...")
    dataloader_drop_true = MLXDataLoader(train_dataset, target_key="label", batch_size=batch_size, shuffle=False, drop_last=True)
    num_batches_from_len = len(dataloader_drop_true)
    print(f"len(dataloader) reports {num_batches_from_len} batches.")

    num_batches_from_iter = 0
    for i, (input_batch, target_batch) in enumerate(dataloader_drop_true):
        num_batches_from_iter += 1
        assert isinstance(input_batch, mx.array), f"Input batch is {type(input_batch)}, expected mx.array"
        assert isinstance(target_batch, mx.array), f"Target batch is {type(target_batch)}, expected mx.array"
        assert input_batch.shape[0] == batch_size, f"Batch {i} has size {input_batch.shape[0]}, expected {batch_size}"

    print(f"Iterating through dataloader yields {num_batches_from_iter} batches.")
    assert num_batches_from_len == num_batches_from_iter, "Mismatch in batch count for drop_last=True"
    print("✅ All batches have the correct shape and batch count is verified.")
