# oleanz

Specialized **100% bit-exact lossless** compressor and decompressor (Rust CLI + library) for Lean 4 `.olean` artifacts (`.olean`, `.olean.server`, `.olean.private`).

Every decompressed file matches the original byte-for-byte (`sha256` verified by default), preserving compatibility with Lake and `leck` (`prepared.json`).

## Why `oleanz`?

General-purpose compressors (`zstd`, `xz`) achieve ~3–4× on Lean 4 `.olean` files because:
- `Name`, `Level`, and `Expr` objects embed random-looking cached 32/64-bit hashes and metadata words (`Data`).
- 64-bit absolute compacted-region pointers dominate (~50% of bytes).
- In Lean 4.36.0's 3-part split format, `.olean.private` accounts for **78.6%** of total bytes and holds thousands of pointers back into `.olean` and `.olean.server`.

`oleanz` applies a reversible, columnar transform before entropy/LZ compression:
1. **Speculative bottom-up hash/`Data` reconstruction**: Recomputes `Name`/`Level`/`Expr` hashes across `.olean → .server → .private` in a unified object-ID space, guarded by a 1-bit verification flag (99.99%+ hit rate; mismatches fall back verbatim, so opaque environment extensions remain 100% exact).
2. **DFS post-order stack elision**: Matches Lean's `object_compactor` left-to-right DFS traversal by scanning children right-to-left against an implicit unreferenced-node stack, removing 36–48% of pointers (and large sibling-subtree skip distances).
3. **Shared-only ID compaction + split pointer streams**: Only the ~14–18% of objects referenced off-stack enter the shared-ID table. Pointers are split by structural role (`app_fn`, `app_arg`, `bind_*`, `const`, `name`, `arr`, `main`), encoded with a 2-tier delta-sorted top-4096 hot table, optional per-role MRU-64 (`s11`, delta on miss) vs pure absolute IDs (`s4`), and a prefix-varint with inline small scalars.
4. **Per-stream compression**: Each of the 26 columnar streams is compressed independently (with a `raw_stream_mask` bitmask so tiny/incompressible streams remain raw).
5. **External pointer dedup & `--ref` context**: Standalone `.olean.private` files deduplicate external pointers into a sorted delta table; passing `--ref Foo.olean --ref Foo.olean.server` restores full cross-segment hash prediction while keeping each archive separate.
6. **Hardened bit-exact safety**: Zero-overhead exception escape stream (`exc_bits`/`exc_bytes`, empty unless triggered) preserves any non-standard `m_rc`, `cs_sz`, `other`, `str_len`, non-NUL/non-UTF-8 string, `mpz.d`, or non-zero padding. Unsupported versions (e.g. future `.olean` v3), unaligned files, or non-shrinking inputs automatically fall back to raw compressed frames. Decoding enforces strict bounds, header SHA-256 tag (4B), per-segment SHA-256, and a configurable `--max-size` limit (default 16 GiB).

## Build

```bash
# Default build (bundled zstd 1.6.0, no external compression library required)
cargo build --release

# Optional xz backend (for offline archival)
cargo build --release --features xz

# Run tests
cargo test --features xz
```

## Usage

```bash
# Compress a module (auto-bundles sibling .olean.server and .olean.private when present)
oleanz compress path/to/Lemmas.olean -o Lemmas.oleanz

# Compress a single file only (do not auto-bundle companions)
oleanz compress path/to/Lemmas.olean.private --single -o Lemmas.private.oleanz

# Compress .olean.private using read-only parent context (same --ref required on decompress)
oleanz compress Lemmas.olean.private --single \
  --ref Lemmas.olean --ref Lemmas.olean.server \
  -o Lemmas.private.oleanz

# Decompress (writes companions before primary .olean atomically; verifies SHA-256)
oleanz decompress Lemmas.oleanz -o out_dir/
oleanz decompress Lemmas.private.oleanz --ref Lemmas.olean --ref Lemmas.olean.server -o out.private

# Parallel directory batch compress / decompress
oleanz compress lib/lean -o compressed_lib -j 12
oleanz decompress compressed_lib -o restored_lib -j 12

# Simpler mode without MRU (--fast / --mode s4) or higher zstd/xz level
oleanz compress Lemmas.olean --fast -l 4
oleanz compress Lemmas.olean -l 12
oleanz compress Lemmas.olean --backend xz -l 6   # requires --features xz

# Inspect metadata / stream breakdown, verify checksums, or benchmark with round-trip check
oleanz info Lemmas.oleanz
oleanz verify Lemmas.oleanz
oleanz bench lib/lean --compare-raw-zstd
```

## Benchmarks (Measured)

Tested on the full official **Lean 4.36.0** `lib/lean` corpus (**2,591 modules / 7,767 files / 1,693.33 MiB**), every single file verified bit-exact after round-trip (0 fallbacks, 0 mismatches), with bundled `zstd 1.6.0`:

| Mode | Total Size (MiB) | Ratio vs Raw | vs Raw `zstd -4` | 1-thread equiv c / d (MB/s)* |
|---|---:|---:|---:|---:|
| Raw (`olean-split-v1` uncompressed) | 1,693.33 | 1.00× | — | — |
| Raw `zstd -4` (concat per module) | 473.05 | 3.58× | 1.00× | 87.8–91.4 / 393.9–414.7 |
| `oleanz` `s4` (`--fast`) `zstd -4` | 113.01 | 14.98× | 4.19× | 54.0 / 74.9 |
| **`oleanz` `s11` (default) `zstd -4`** | **111.31** | **15.21×** | **4.25×** | **49.5 / 69.6** (`d=139.0` w/ `--no-verify`) |
| `oleanz` `s11` `zstd -12` | 106.51 | 15.90× | 4.44× | 31.8 / 70.7 |

Per-package (`s11 zstd -4`): `Std` 275.95 → 15.53 MiB (**17.76×**), `Init` 348.99 → 19.83 MiB (**17.60×**), `Lean` 978.00 → 69.45 MiB (**14.08×**), `Lake` 85.33 → 6.13 MiB (**13.92×**).

Representative single modules (all verified bit-exact):

| Target | Raw | Raw `zstd -4` | `s11 zstd -4` | `s11 xz -6` |
|---|---:|---:|---:|---:|
| `Init/Data/BitVec/Lemmas` (3-part) | 13.75 MiB | 4.61 MiB (2.98×) | **728.6 KiB (19.33×)** | **601.2 KiB (23.42×)** |
| `Std/Data/DTreeMap/Internal/Lemmas` (3-part) | 11.72 MiB | 3.51 MiB (3.34×) | **633.5 KiB (18.94×)** | **499.7 KiB (24.01×)** |
| `Lean/Elab/App` (3-part) | 7.07 MiB | 1.85 MiB (3.82×) | **547.7 KiB (13.22×)** | **454.3 KiB (15.94×)** |
| `BitVec/Lemmas.olean.private` (no `--ref`) | 12.45 MiB | 4.28 MiB (2.91×) | 2.93 MiB (4.25×) | — |
| `BitVec/Lemmas.olean.private` (**with `--ref`**) | 12.45 MiB | 4.28 MiB (2.91×) | **646.0 KiB (19.74×)** | — |
| `Bench.olean` (Lean 4.29.1, v2 single) | 73.2 KiB | 20.7 KiB (3.54×) | **5.2 KiB (13.95×)** | — |

\* *Throughput note*: Measured under 12-thread load on an x86_64 CPU **without SHA-NI** (pure-Rust SHA-256 runs at ~149 MB/s per core and is included in both `oleanz` compress and default decompress timings, whereas the raw `zstd -4` baseline does not hash). Excluding decompression SHA-256 (`--no-verify`), `s11` decodes at **139.0 MB/s** 1-thread equiv (in CI pipelines that already hash `.olean`s with SHA-256, the header digest is reused rather than duplicated).

## Archive Format (`OLNZ\x01`)

```text
magic[4] = "OLNZ" | version[1] = 1 | mode[1] (0=raw,1=s11,2=s4) | backend[1] (0=none,1=zstd,2=xz) | flags[1]
n_refs: uleb | (orig_len: uleb, sha256[32]) * n_refs
n_segs: uleb | (kind[1], orig_len: uleb, sha256[32]) * n_segs
header_sha256_prefix[4]
payload:
  - mode 0 (raw): comp_len: uleb | bytes[comp_len]
  - mode 1/2:     n_streams[1]=26 | raw_stream_mask[4 LE] | orig_len[26] | comp_len[26] | stream_bytes...
```

Note: If a `--ref` compression falls back to `mode 0` (raw), `n_refs` is written as `0`; decompressing a raw fallback accepts either empty or supplied `--ref` arguments.

## Known Limitations

- **Standalone `.olean.private` without `--ref`** drops from ~19.7× to ~4.25× because cross-region references into `.olean`/`.server` break bottom-up hash chaining. Always bundle all 3 parts or pass `--ref`.
- **Lean 4 `.olean` v1** (pre-4.22) header parsing is implemented but has only been tested synthetically; all real-world tests above are `.olean` v2 (Lean 4.29.1 and 4.36.0).
- **Mathlib / downstream proof corpora** have not yet been benchmarked here (only Lean 4.36.0 `Init`/`Std`/`Lean`/`Lake` and `Bench.olean`).
