# Third-party notices

This repository is Apache-2.0 (`LICENSE`). A few files contain material from other projects, under their own licenses:

| file | origin | license |
|---|---|---|
| `moe/npu/dsp/cmake-toolchain.cmake` | strongtz/llama.cpp, branch sc8280xp-v68 (d57f190), `ggml/src/ggml-hexagon/htp/cmake-toolchain.cmake`, unchanged | MIT (below) |
| `moe/npu/dsp/q8bnpu_mm.c` (HMX tile dot-product helpers, marked in the file) | same fork, `hmx-mm-kernels-tiled.h` | MIT (below) |
| `logs/moe/quality/long/corpus-long.txt` (test text for long-context KLD) | llama.cpp documentation | MIT (below) |
| `port/gen_gemv_th.py`, `port/patches/*`, shader conversion inputs | EwokOS (`hardwares/qcom/8gen3/system/libs/kuda`) | Apache-2.0 |

Not included and not redistributed: the Qualcomm Hexagon SDK (install it yourself under its license), EwokOS and llama.cpp sources
(fetched by `scripts/fetch-sources.sh`), model weights.

## MIT License (llama.cpp / ggml, including the strongtz V68 fork)

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
