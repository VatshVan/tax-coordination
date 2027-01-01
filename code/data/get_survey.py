"""Download the 2025 Survey of Consumer Finances (public files of the Federal Reserve Board, about 36 MB)."""

import os
import urllib.request

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scf')
SOURCE = 'https://www.federalreserve.gov/econres/files/'
# Summary extract, full data, replicate weights
FILES = ('scfp2025excel.zip', 'scf2025s.zip', 'scf2025rw1s.zip')

if __name__ == '__main__':
    os.makedirs(FOLDER, exist_ok=True)
    for name in FILES:
        urllib.request.urlretrieve(SOURCE + name, os.path.join(FOLDER, name))
