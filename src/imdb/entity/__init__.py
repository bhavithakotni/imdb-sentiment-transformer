from dataclasses import dataclass
from pathlib import Path
@dataclass(frozen=True)
class DataingestionConfig:
    root_dir: Path
    source_url: Path
    unzip_dir: Path
    local_file_dir: Path
@dataclass(frozen=True)
class input_dataConfig:
    root_dir: Path
    model_dir: Path
    d_model: int
    num_heads: int
    dff: int
    num_words: int
    max_seq_len: int
    batch_size: int
    local_file: Path
@dataclass(frozen=True)
class MHAConfig:
    root_dir: Path
    model_dir: Path
    d_model: int
    num_heads: int
    dff: int
    num_words: int
    max_seq_len: int
    batch_size: int
@dataclass(frozen=True)
class ClassifierConfig:
    root_dir: Path
    model_dir: Path
    d_model: int
    num_heads: int
    dff: int
    num_words: int
    max_seq_len: int
    batch_size: int
   