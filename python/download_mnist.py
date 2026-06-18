#!/usr/bin/env python3
"""Download MNIST dataset."""
import urllib.request, os

BASE = "https://yann.lecun.com/exdb/mnist/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

def main():
    os.makedirs("../data", exist_ok=True)
    import gzip
    for fname in FILES:
        url = BASE + fname
        out = f"../data/{fname}"
        if os.path.exists(out.replace(".gz", "")):
            print(f"{fname} already exists")
            continue
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, out)
        with gzip.open(out, "rb") as gz:
            data = gz.read()
        dest = out.replace(".gz", "")
        with open(dest, "wb") as f:
            f.write(data)
        print(f"Saved {dest}")
    print("Done!")

if __name__ == "__main__":
    main()
