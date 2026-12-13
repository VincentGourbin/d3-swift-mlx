# Third-party notices

This repository is MIT-licensed (see `LICENSE`). It ports, and derives code from, the following work.

## d3.1-nano (vLLM Semantic Router)

The prompt contract, the question and answer rules, the composed-request rules (references, refusals), the
state-once attention plan, the image and video budgets and the HTTP contract follow the runtime shipped with
the model, https://huggingface.co/vllm-sr/d3.1-nano @ `2235850e24a41221d669e87578e87f845dd3388b`
(`d3_runtime.py`, `d3_format.py`, `d3_compose.py`, `d3_server.py`).

- d3.1-nano (Decision 3.0), Copyright 2026 vLLM Semantic Router Team
- License: Apache License 2.0 (the weights too). The package's NOTICE lists: Qwen/Qwen3.5-2B, vllm-sr/d3-turbo,
  vllm-sr/d3-ultra (Apache-2.0), and portions Copyright (c) Base Labs, Baseten, under the MIT License:

```
MIT License

Copyright (c) Base Labs, Baseten

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

Files derived from it carry a header naming the upstream file. The Apache-2.0 text and the NOTICE obligations
apply to those parts. The weights are not part of this repository: `d3 download` fetches them from the Hub.

## d3-edge, d3-lite, d3-nano, d3-mini, d3-flash (vLLM Semantic Router)

- Source: https://huggingface.co/vllm-sr/<name> at the revisions pinned in `Sources/D3Core/Loading/D3Packages.swift`.
- License: Apache License 2.0 (the same LICENSE file as d3.1-nano). Each package's NOTICE reads
  "<name> (Decision 3.0), Copyright 2026 vLLM Semantic Router Team, Built on Qwen/Qwen3.5-<size> (Apache-2.0)",
  with 0.8B for d3-edge and d3-lite, 2B for d3-nano, 4B for d3-mini and 9B for d3-flash.
- `TextModel.prompts` and `D3Runtime.runPrompts` follow `PromptEncoder` and `D3.run` of vllm-sr/d3-lite's
  `d3_runtime.py` @ `6c01fba`.

## Qwen3.5 and transformers

The text and vision towers follow `Qwen3_5Model` and the Qwen3-VL image and video processors of Hugging Face
transformers 5.17.0 (Copyright The Qwen Team and The HuggingFace Inc. team, Apache-2.0).

## haru-swift-mlx (same author)

`Dense`, the Gated DeltaNet Metal kernel (itself from mlx-lm, Copyright (c) Apple Inc., MIT), the pinned
downloader and `MLXWorker` come from https://github.com/VincentGourbin/haru-swift-mlx (MIT).

## Pillow

`Sources/D3Core/Media/Resampler.swift` ports Pillow's antialiased bicubic resampling (`libImaging/Resample.c`),
which torchvision's uint8 path reproduces.

```
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```

`ImageDecoder`'s CMYK conversion follows Pillow's `cmyk2rgb` (`libImaging/Convert.c`), under the same licence.

## Swift packages

mlx-swift (Apple, MIT), swift-argument-parser (Apple, Apache-2.0), swift-transformers (Hugging Face, Apache-2.0).
