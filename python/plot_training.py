#!/usr/bin/env python3
"""Plot training curves from log output."""
import re, sys
import matplotlib.pyplot as plt

def parse(log):
    epochs, losses, accs = [], [], []
    for line in open(log):
        m = re.search(r"Epoch\s+(\d+)\s+\|\s+loss=([\d.]+)\s+\|\s+acc=([\d.]+)", line)
        if m:
            epochs.append(int(m.group(1)))
            losses.append(float(m.group(2)))
            accs.append(float(m.group(3)))
    return epochs, losses, accs

if __name__ == "__main__":
    _, losses, accs = parse(sys.argv[1] if len(sys.argv)>1 else "training.log")
    fig, (ax1,ax2) = plt.subplots(1,2,figsize=(10,4))
    ax1.plot(losses); ax1.set_title("Loss"); ax1.grid(alpha=0.3)
    ax2.plot(accs); ax2.set_title("Accuracy (%)"); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Saved training_curves.png")
