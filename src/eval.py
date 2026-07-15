"""Inference helpers.

The returned dataframe is written as Apache Parquet by ``run_experiment``.  It
contains every source dataset column and one additional ``model_pred`` column.
For the Transformers text-generation pipeline, each value in that column is a
mapping with a ``generated_text`` field.
"""

import numpy as np
import pandas as pd
import torch
from datasets import Dataset


def _inference_model(eval_cfg, pl, test_dataset):
    model_preds = []

    with torch.inference_mode(), torch.amp.autocast('cuda'):
        num_splits = min(eval_cfg.num_splits, len(test_dataset))
        if num_splits < 1:
            return []

        for i, split in enumerate(np.array_split(np.arange(len(test_dataset)), num_splits)):
            print(f"Run {i} with split [{split[0]}, {split[-1]}]", flush=True)

            model_pred = pl(
                test_dataset.select(split)['text_wa_answer'],
                return_full_text=False,
                max_new_tokens=eval_cfg.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                batch_size=eval_cfg.batch_size,
            )
            model_preds += model_pred

            if eval_cfg.empty_cache:
                torch.cuda.empty_cache()

    model_preds_merged = []
    for prediction in model_preds:
        if isinstance(prediction, list):
            model_preds_merged.extend(prediction)
        else:
            model_preds_merged.append(prediction)

    return model_preds_merged


def _preds_to_df(model_preds, test_dataset: Dataset) -> pd.DataFrame:
    preds_df: pd.DataFrame = test_dataset.to_pandas()
    preds_df.insert(
        loc=len(preds_df.columns),
        column='model_pred',
        value=model_preds
    )

    return preds_df


def make_preds(config, pl, test_dataset: Dataset) -> pd.DataFrame:
    eval_cfg = config.evaluation_config
    
    model_preds = _inference_model(eval_cfg, pl, test_dataset)

    preds_df = _preds_to_df(model_preds, test_dataset)

    return preds_df
