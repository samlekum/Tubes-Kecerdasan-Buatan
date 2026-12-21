"""Load CSV, bikin target multi-kelas dari G,C,B,A, lalu split train/test."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import config
from augment import augment
from features import build_features


def load_data(path=config.DATA_PATH):
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df


def build_target(df):
    """Gabung G,C,B,A jadi satu string, mis. 1,0,0,1 -> '1001' -> 'LG (A-G)'."""
    code = df[config.LABEL_COLS].astype(int).astype(str).agg("".join, axis=1)
    return code.map(lambda c: config.FAULT_NAMES.get(c, f"Unknown ({c})"))


def split_random(df):
    """Split acak berstratifikasi (dilakukan SEBELUM augmentasi)."""
    return train_test_split(df, test_size=config.TEST_SIZE,
                            random_state=config.RANDOM_STATE,
                            stratify=build_target(df))


def split_block(df):
    """
    Uji yang lebih keras: tiap blok baris berurutan dengan kelas yang sama,
    bagian TERAKHIR jadi test. Sampel simulasi yang bertetangga (hampir kembar)
    jadi tidak tersebar ke train dan test sekaligus.
    """
    y = build_target(df)
    block = (y != y.shift()).cumsum()
    pos = df.groupby(block).cumcount()
    size = block.map(block.value_counts())
    is_test = pos >= size * (1 - config.TEST_SIZE)
    return df[~is_test], df[is_test]


def to_xy(df, use_augment=False):
    if use_augment:
        df = augment(df)
    return build_features(df), build_target(df)


def make_train_set(train_df):
    """
    Data latih + fold CV. Fold dibagi berdasarkan baris ASLI, sehingga sebuah baris
    dan hasil rotasinya selalu berada di fold yang sama.
    """
    train_df = train_df.assign(origin=range(len(train_df)))
    full = augment(train_df) if config.AUGMENT else train_df.reset_index(drop=True)
    origin = full["origin"].to_numpy()
    y_orig = build_target(train_df)
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                          random_state=config.RANDOM_STATE)
    folds = [(np.flatnonzero(np.isin(origin, tr)), np.flatnonzero(np.isin(origin, va)))
             for tr, va in skf.split(train_df, y_orig)]
    return build_features(full), build_target(full), folds
