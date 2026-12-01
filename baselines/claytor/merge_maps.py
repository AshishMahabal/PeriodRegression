"""Merge the two disjoint row-halves of the synthetic map array (rows not built are all zero)."""
import sys, numpy as np
a = np.load(sys.argv[1], mmap_mode="r"); b = np.load(sys.argv[2], mmap_mode="r")
rows_b = np.load(sys.argv[4])
out = np.array(a)
out[rows_b] = b[rows_b]
np.save(sys.argv[3], out)
print("merged", out.shape, "zero images:", int((out.reshape(len(out), -1).max(1) == 0).sum()))
