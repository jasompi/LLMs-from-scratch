from typing import Iterator, Tuple, List
import mlx.core as mx
import mlx.data as mdx
import tiktoken


class MLXDataLoader:
    """
    A re-iterable data loader that wraps an mdx.Stream.

    This class consumes an mdx.Stream upon initialization, materializes the
    batches, and converts them into MLX arrays. This allows for multiple
    iterations over the dataset and direct use of `len()`.
    """
    def __init__(self, stream: mdx.Stream):
        # Materialize the stream into a list of batches to allow for re-iteration
        self.batches: List[Tuple[mx.array, mx.array]] = []
        for batch in stream:
            input_ids = mx.array(batch["input_ids"])
            target_ids = mx.array(batch["target_ids"])
            self.batches.append((input_ids, target_ids))

    def __iter__(self) -> Iterator[Tuple[mx.array, mx.array]]:
        """Returns an iterator that yields batches as tuples of MLX arrays."""
        return iter(self.batches)

    def __len__(self) -> int:
        """Returns the total number of batches."""
        return len(self.batches)


def create_mlx_dataloader(txt: str, batch_size: int = 4, max_length: int = 256,
                          stride: int = 128, shuffle: bool = True, drop_last: bool = True) -> MLXDataLoader:
    """
    Creates an MLX data loader for a GPT-style language model.

    This function processes a text file, tokenizes it, and then uses a
    sliding window to create input and target sequences. It then uses
    the MLX data library to create an efficient data stream for training.

    Args:
        txt (str): The input text to be processed.
        batch_size (int): The number of samples per batch.
        max_length (int): The maximum length of the input and target sequences.
        stride (int): The stride (step size) for the sliding window.
        shuffle (bool): Whether to shuffle the data stream.
        drop_last (bool): Whether to drop the last batch if it's smaller than the batch size.

    Returns:
        MLXDataLoader: A re-iterable data loader that yields batches of (input_ids, target_ids) as MLX arrays.
    """
    # Initialize the tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Tokenize the entire text
    token_ids = mx.array(tokenizer.encode(txt, allowed_special={"<|endoftext|>"}))
    print(f"type of tokens: {type(token_ids)}")
    if len(token_ids) < max_length + 1:
        raise ValueError("Number of tokenized inputs must at least be equal to max_length + 1")

    # Create a list of tuples for the sliding window
    data_list = []
    for i in range(0, len(token_ids) - max_length, stride):
        input_chunk = token_ids[i:i + max_length]
        target_chunk = token_ids[i + 1: i + max_length + 1]
        data_list.append({"input_ids": input_chunk, "target_ids": target_chunk})
    
    # Manually handle drop_last by truncating the list of samples
    if drop_last:
        num_samples = len(data_list)
        num_to_keep = (num_samples // batch_size) * batch_size
        data_list = data_list[:num_to_keep]

    # Create the MLX data stream from the list of samples
    data_buffer = mdx.buffer_from_vector(data_list)

    # Apply shuffling and batching
    if shuffle:
        data_buffer = data_buffer.shuffle()

    # Batch and convert to mlx arrays
    data_stream = data_buffer.batch(batch_size)

    return MLXDataLoader(data_stream)

if __name__ == '__main__':
    # --- Example Usage ---
    
    # Simple example text
    example_text = "Hello, my name is GPT. I am a language model. I can write and answer questions. The quick brown fox jumps over the lazy dog."
    
    # Create the MLX data loader
    mlx_dataloader = create_mlx_dataloader(
        txt=example_text,
        batch_size=3,
        max_length=4,
        stride=4,
        shuffle=False,
    )
    
    print(f"type of mlx_dataloader: {type(mlx_dataloader)}")
    print(f"len of mlx_dataloader: {len(mlx_dataloader)}")
    
    print("Iterating through the MLX data loader:")
    for i, (input_ids, target_ids) in enumerate(mlx_dataloader):
        print(f"\nBatch {i+1}:")
        print("Input IDs shape:", input_ids.shape)
        print("Target IDs shape:", target_ids.shape)
        print("Input IDs:", input_ids)
        print("Target IDs:", target_ids)
        print("Input IDs type:", type(input_ids))
        print("Target IDs type:", type(target_ids))

        # Decode and print the text for clarity
        tokenizer = tiktoken.get_encoding("gpt2")
        input_text = [tokenizer.decode(ids.tolist()) for ids in input_ids]
        target_text = [tokenizer.decode(ids.tolist()) for ids in target_ids]
        print("Decoded Input:", "\n".join([repr(line) for line in input_text]))
        print("Decoded Target:", "\n".join([repr(line) for line in target_text]))
