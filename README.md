# The forgetting test

Does an AI with a compressed memory still know what the page says?

<a href="demo/forgetting.mp4"><img src="demo/quarter.png" width="420" alt="A model that read the Hudson River landing report, with its memory cut to a quarter by SnapKV. Asked how high the airplane was when it met the birds, it says 2,188 feet. The report says 2,818. It matches the full-memory model's next word 92% of the time and can still find 7 of 37 facts."></a>

[Watch the 15-second version](demo/forgetting.mp4)

Compressing a language model's memory (its KV cache) makes long documents cheaper to work with. The usual check is whether the model's next word still matches. This test asks something simpler: change one fact in a long document, ask about it, and see whether the answer changes too.

- 12 public accident reports from the US National Transportation Safety Board, about 9,000 words of each.
- 408 exact details (heights, times, speeds, names). Each one gets a second version of the report where only that detail is different. (`facts/` holds 443. The other 35 sit in the last stretch of a report, which is kept for the next-word score.)
- The memory is compressed **before** any question is seen. Then every question is asked of both versions.
- A fact counts as kept only if the answer is right for the original **and** for the changed page. A guess, or something the model remembered from training, cannot pass both.

## Results

| What is kept | Memory | Facts kept, Qwen3-4B (383) | Same next word | Facts kept, Llama-3.1-8B (396) | Same next word |
|---|---|---|---|---|---|
| Full memory | all | **100%** | 100% | **100%** | 100% |
| Every token kept, 4-bit numbers | 1/4 | **99%** | 98% | **99%** | 97% |
| Every token kept, 2-bit numbers | 1/6 | **84%** | 87% | **88%** | 87% |
| KVzip | 1/4 | **97%** | 91% | **96%** | 93% |
| Expected Attention | 1/4 | **82%** | 87% | **72%** | 87% |
| StreamingLLM (first and most recent) | 1/4 | **26%** | 88% | **25%** | 90% |
| SnapKV | 1/4 | **15%** | 90% | **22%** | 92% |
| Smallest key norm | 1/4 | **3%** | 58% | **6%** | 85% |
| Random | 1/4 | **1%** | 62% | **0%** | 27% |

The number in brackets is how many of the 408 the full memory got right in both versions. Those are the ones counted.

At other sizes (facts kept, Qwen / Llama):

| | 1/2 | 1/4 | 1/10 |
|---|---|---|---|
| KVzip | 99% / 98% | 97% / 96% | 79% / 88% |
| Expected Attention | 98% / 95% | 82% / 72% | 9% / 11% |
| StreamingLLM (first and most recent) | 50% / 50% | 26% / 25% | 10% / 10% |
| SnapKV | 36% / 46% | 15% / 22% | 3% / 8% |

Read it across: at a quarter of the memory, the four published ways of choosing what to keep (KVzip, Expected Attention, StreamingLLM, SnapKV) score within six points of each other on the next word. The facts they keep run from 15% to 97%.

## What to keep in mind

- **SnapKV is out of its element here.** It was made to see the question while it chooses what to keep. In this test nothing sees the question first, which is the case when one saved document serves many later questions. KVzip was made for that case, and its paper makes this point.
- The two "rounding" rows keep every token and store it in fewer bits, in the layout of KIVI. They are rounded once and then used as normal numbers, so memory is as stated and speed was not measured.
- Facts are counted only where the full memory got both versions right.
- Two small models, one kind of document, exact details only. It says nothing about summaries or reasoning.
- The questions and replacement values were written by a model and checked by program: each detail appears once, and each replacement is different.

## Run it

```
pip install "kvpress==0.5.5" "transformers>=4.56,<5.3" accelerate
python swap.py AAR1003 Qwen/Qwen3-4B-Instruct-2507
python score.py out/rows.jsonl
```

`python table.py` prints the tables above from `results/`.

One report takes about 20 minutes on a 24 GB card. `results/` has every answer behind the table.

We followed these steps once from an empty environment, on a different card and a newer PyTorch, for four of the methods on the Hudson River report. A few answers were worded differently. The counts were the same: 37, 37, 36 and 7 of 37 for full memory, 4-bit, KVzip and SnapKV. A wrong answer can come out as another wrong answer: SnapKV put the airplane at 2,188 feet in our run (the one in the video and in `results/`) and at 2,118 in this one. The report says 2,818.

## Add your method

Run it and open a pull request with your numbers, good or bad.

**If it runs in kvpress**, add a line to `METHODS` in `swap.py`, then:

```
ARMS=full,yours python swap.py AAR1003 your/model
```

**If it does not**, take the pages and questions as plain text and use your own code:

```
python pages.py > pages.jsonl
```

Each line is one page with its questions. Write one line of answers for each, once for your method and once for the same model with its full memory (`"method": "full", "ratio": 0`):

```
{"report": "AAR1003", "version": "A", "model": "your-model", "method": "yours", "ratio": 0.75, "answers": {"AAR1003-00": "1524:54"}}
```

`ratio` is the share of memory removed. If your method keeps everything and reads less of it, put 0 and say in the pull request how much it reads. Then `python score.py answers.jsonl` counts the facts.

To keep it fair:

- The memory is compressed before any question is seen, and every question starts from that same memory.
- The page comes first and the question right after it, in one user turn of the model's own chat format. Thinking off, no sampling, up to 72 new tokens.
- Run all 12 reports, or say which ones you ran. A fact with no answer counts as lost.
- Put the raw answers in `results/`, and link the code that made them.

## Credit

- [ExactRecall-KV](https://github.com/m2g-ai/exact-recall-kv) (Chueh, Huang and Fei, 2026) showed first that next-word scores can improve while exact recall fails, using planted codes in long texts. This test uses real reports and a changed copy of each.
- [KVzip](https://arxiv.org/abs/2505.23416), [SnapKV](https://arxiv.org/abs/2404.14469), [StreamingLLM](https://arxiv.org/abs/2309.17453), [Expected Attention](https://arxiv.org/abs/2510.00636), [KIVI](https://arxiv.org/abs/2402.02750), run through NVIDIA's [kvpress](https://github.com/NVIDIA/kvpress).
- Asking a changed copy to tell reading from remembering follows earlier work such as NQ-Swap.
- The reports are works of the US government and in the public domain. The code is under the [MIT license](LICENSE).

Made by [House of Vibe](https://houseofvibe.ai).
