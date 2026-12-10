"""Use the existing bounded projection cache in the 4096 SFT worker."""

from pathlib import Path

path = Path("qwen_native_skip_sft.py")
source = path.read_text()
entry = 'if __name__ == "__main__":\n    main()\n'
if source.count(entry) != 1:
    raise ValueError("Cannot locate the worker entry")
path.write_text(source.replace(entry, '''if __name__ == "__main__":
    rows = int(os.environ.get("SKIPLLM_BENCH_REPLAY_CACHE_ROWS", 0))
    if rows and sys.argv[1] == "worker":
        from sft_probe import probe_scope

        out = Path(sys.argv[sys.argv.index("--out") + 1])
        with probe_scope(sys.modules[__name__], replay_projection_rows=rows) as stats:
            main()
        rank = os.environ["RANK"]
        write_json(out / f"benchmark-replay-rank-{rank}.json",
                   dict(rows_per_loss_per_microbatch=rows,
                        cached_rows=stats["saved_replay_projection_rows"]))
    else:
        main()
''', 1))
