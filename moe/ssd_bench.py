#!/usr/bin/env python3 -I
"""SSD read benchmark with O_DIRECT (bypasses page cache): sequential + random chunk reads at several sizes and queue depths (threads)."""
import os, sys, time, mmap, random, threading
path = sys.argv[1]; size = os.path.getsize(path)
def run(chunk, threads, seconds, seq):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    stop = time.time() + seconds; tot = [0] * threads; cnt = [0] * threads
    def w(i):
        buf = mmap.mmap(-1, chunk); rnd = random.Random(i); pos = (size // threads) * i // chunk * chunk
        while time.time() < stop:
            if seq: off = pos; pos = pos + chunk if pos + chunk < size else 0
            else: off = rnd.randrange(0, (size - chunk) // 4096) * 4096
            n = os.preadv(fd, [buf], off); tot[i] += n; cnt[i] += 1
    ts = [threading.Thread(target=w, args=(i,)) for i in range(threads)]
    t0 = time.time(); [t.start() for t in ts]; [t.join() for t in ts]; dt = time.time() - t0; os.close(fd)
    return sum(tot) / dt / 1e9, sum(cnt) / dt
print('size GiB %.1f' % (size / 2**30))
for seq, chunk, th in [(1, 4 << 20, 4), (1, 4 << 20, 1), (0, 4 << 10, 32), (0, 768 << 10, 1), (0, 768 << 10, 4), (0, 768 << 10, 8), (0, 768 << 10, 16), (0, 768 << 10, 32), (0, 2 << 20, 8)]:
    gbs, iops = run(chunk, th, 4, seq)
    print(f"{'seq ' if seq else 'rand'} chunk {chunk >> 10:5d} KiB threads {th:2d}: {gbs:6.2f} GB/s  {iops:9.0f} IO/s")
