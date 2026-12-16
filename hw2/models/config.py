"""Параметры исходного эксперимента."""




SEED = 42
TOP_K = 10
HISTORY_FRACTION = 0.6
ATTR_FRACTION = 0.2
ANCHORS_PER_USER = 2
M = 100

REL_POSITIVE = 0.3
REL_NEGATIVE = 0.05
REL_ANCHORS = {'train': 700, 'validation': 150, 'test': 150}
REL_CANDIDATES = 20
STOP_WORDS = set('это как для что или при про его она они все был была были есть уже ещё чем без над под так кто где когда если чтобы после перед только'.split())

LEXICAL_DIM = 128
BEHAVIOR_DIM = 64
K_PER_SOURCE = 100
HNSW_LINKS = 32
HNSW_EF_CONSTRUCTION = 100
HNSW_EF_SEARCH = 256
