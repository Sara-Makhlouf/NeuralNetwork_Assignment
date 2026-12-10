import numpy as np
from Core.tensor import Tensor


class Dataset:
    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, *arrays):
        if not arrays:
            raise ValueError("TensorDataset requires at least one array")
        lengths = {len(array) for array in arrays}
        if len(lengths) != 1:
            raise ValueError("all tensors must have the same first dimension")
        self.arrays = tuple(np.asarray(array) for array in arrays)

    def __getitem__(self, index):
        return tuple(array[index] for array in self.arrays)

    def __len__(self):
        return len(self.arrays[0])


class DataLoader:
    def __init__(self, dataset, batch_size=1, shuffle=False, drop_last=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):
        indices = np.arange(len(self.dataset)).tolist()
        if self.shuffle:
            np.random.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]
            if len(batch_indices) < self.batch_size and self.drop_last:
                break
            items = [self.dataset[index] for index in batch_indices]
            yield tuple(
                Tensor(np.asarray([item[i] for item in items]), requires_grad=False)
                for i in range(len(items[0]))
            )

    def __len__(self):
        count = len(self.dataset) // self.batch_size
        if not self.drop_last and len(self.dataset) % self.batch_size:
            count += 1
        return count
