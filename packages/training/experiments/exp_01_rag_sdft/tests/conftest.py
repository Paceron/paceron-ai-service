import sys
from pathlib import Path

# El experimento es una carpeta autocontenida: sus tests importan rag_sdft_01 desde acá.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
