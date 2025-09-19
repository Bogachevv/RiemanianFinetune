from datasets import load_dataset, DatasetDict

from omegaconf import OmegaConf

__all__ = ['load_dataset']


def load_dataset(config) -> DatasetDict:
    dataset_path = config.dataset_path
    dataset_in_memory = config.get('dataset_in_memory', False)

    instruction_dataset = DatasetDict.load_from_disk(dataset_path, keep_in_memory=dataset_in_memory)

    return instruction_dataset
