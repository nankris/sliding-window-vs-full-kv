# :8085 dropped mid-run; 116 rows were connection errors, not scores

At 17:00:08 IST on 2026-11-10 the kernel OOM-killed llama-server pid 266945
(anon-rss about 8.1 GiB). Our quality server was pid 264900 on 127.0.0.1:8085
(Qwen3-0.6B Q8, `-c 8192`, 2 threads). Item 20 (`window-512`, depth 0.0,
seed 47, maple) failed with `RemoteDisconnected`; every later request failed
with `Connection refused`.

`run_needles.py` treated those exceptions as finished rows (empty output,
`hit=False`, often `wall_s=0`). That wrote 116 invalid rows and made a naive
resume think the job was done. Those rows must not be used for H1–H3.

Valid rows kept: the first 19 (all depth 0.0, real completions, wall > 0.5 s).
The mixed file is in `results/archived_oom_crash/`.

Port 8084 was later back up under a new pid (Qwen3-1.7B, the always-on job).
This experiment did not start, stop, or reconfigure :8083 or :8084.

Rerun uses `-c 5120` (prompts are ~4,160 tokens) and q8 KV cache to leave
headroom next to the :8084 job, and the runner now aborts instead of
recording a dead-server miss.

## Second drop, 2026-11-10 17:57 IST

The resumed run reached 75 valid rows (through depth 0.50, seed 47 maple sink)
and then item 76 got `RemoteDisconnected`. `run_needles.py` retried, saw
health ≠ 200, and aborted without writing error rows. dmesg: at 17:57:24 IST
the kernel OOM-killed llama-server pid 277306 (anon-rss about 6.0 GiB). Our
:8085 process (pid 275257) was gone after that. Ports 8083 and 8084 were not
touched by this experiment. Other agents later had llama-server processes on
:18081 and :18082; those were left alone.

Cause of the RSS climb: llama-server default `--cache-ram` is 8192 MiB, so
unique 4,160-token prefixes accumulated in the prompt cache. The restart uses
`--cache-ram 256`.
