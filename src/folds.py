from pathlib import Path
from typing import Any

def configure_fold(config: dict[str, Any], fold: int) -> dict[str, Any]:
    if fold not in range(1, 6): raise ValueError('fold must be 1..5')
    data=config['data']; strategy=data.get('split_strategy','five_fold')
    if strategy == 'holdout_82':
        if fold != 1: raise ValueError('The 8:2 holdout has a single split; use --fold 1')
        base=Path('data/splits/holdout_82')
        data['train_csv']=str(base/'train.csv'); data['val_csv']=str(base/'val.csv')
        data['test_csv']=data['val_csv']
    elif strategy == 'train40_test10':
        if fold != 1: raise ValueError('The 40:10 split has a single split; use --fold 1')
        base=Path('data/splits/train40_test10')
        data['train_csv']=str(base/'train.csv'); data['test_csv']=str(base/'test.csv')
        data['val_csv']=None
    elif strategy == 'train40_test10_5fold':
        base=Path('data/splits')/f'fold_{fold}'
        data['train_csv']=str(base/'train.csv'); data['test_csv']=str(base/'val.csv')
        data['val_csv']=None
    elif strategy == 'train40_shared_validation_5fold':
        base=Path('data/splits')/f'fold_{fold}'
        data['train_csv']=str(base/'train.csv'); data['val_csv']=str(base/'val.csv')
        data['test_csv']=data['val_csv']
    elif strategy == 'holdout_82_5fold':
        base=Path('data/splits/holdout_82_5fold')/f'fold_{fold}'
        data['train_csv']=str(base/'train.csv'); data['val_csv']=str(base/'val.csv')
        data['test_csv']=data['val_csv']
    elif strategy == 'five_fold':
        base=Path('data/splits')/f'fold_{fold}'
        for split in ('train','val','test'): data[f'{split}_csv']=str(base/f'{split}.csv')
    elif strategy == 'balanced_five_fold':
        base=Path('data/splits/balanced_5fold')/f'fold_{fold}'
        for split in ('train','val','test'): data[f'{split}_csv']=str(base/f'{split}.csv')
    else: raise ValueError(f'Unknown split strategy: {strategy}')
    data['stats_file']=str(base/'train_stats.json')
    config['normalization']['mean']=None; config['normalization']['std']=None
    config['training']['seed']=42
    config['fold']=fold
    return config
