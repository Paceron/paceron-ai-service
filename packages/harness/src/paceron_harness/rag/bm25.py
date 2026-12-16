"""BM25 (Okapi) y tokenización simple para español."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np

# Sin tildes, porque se comparan después de normalizar.
STOPWORDS_ES = frozenset(
    """
    a al algo algun alguna algunas alguno algunos ante antes aqui asi aun cada como con contra cual cuales
    cuando cuanto de del desde donde dos durante e el ella ellas ello ellos en entre era eres es esa esas
    ese eso esos esta estan estar estas este esto estos estoy fue fueron ha hay hace hacer hasta la las le
    les lo los mas me mi mis mucho muchos muy nada ni no nos nosotros o otra otras otro otros para pero
    poco por porque puede puedo que quien quienes se sea ser si sin sobre son su sus tambien tan tanto te
    tengo tiene ti todo todos tu tus un una unas uno unos vos y ya yo
    """.split()
)

_WORD = re.compile(r"\w+")


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def tokenize_es(text: str) -> list[str]:
    words = _WORD.findall(_strip_accents(text.lower()))
    return [w for w in words if w not in STOPWORDS_ES]


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in documents]
        self.lengths = np.array([len(d) for d in documents], dtype=np.float64)
        self.avgdl = float(self.lengths.mean()) if documents else 0.0
        n = len(documents)
        df = Counter(term for d in documents for term in set(d))
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype=np.float64)
        if not self.avgdl:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)
        for term in set(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            f = np.array([tf.get(term, 0) for tf in self.tf], dtype=np.float64)
            out += idf * f * (self.k1 + 1) / (f + norm)
        return out
