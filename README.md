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
3. **Shared-only ID compaction + split pointer streams**: Only the ~14–18% of objects referenced off-stack enter the shared-ID table. Pointers are split by structural role (`app_fn`, `app_arg`, `bind_*`, `const`, `name`, `arr`, `main`), encoded with a 2-tier delta-sorted top-4096 hot table, per-role MRU-64 (`s12`/`s11`, delta on miss) vs pure absolute IDs (`s4`), and a prefix-varint with inline small scalars.
4. **`s13` Canonical Pre-Order DFS + `SPINE(k)` + Range Coder (`v0.4.0` default)**:
   - Replaces post-order traversal with a reversible **Canonical Pre-Order DFS** and flattens curried application chains `App(App(...App(h, a_1)...), a_k)` into `SPINE(k)` super-tokens (folding `k = 1..=4` `(h_inline, arg_mask)` into single-byte tokens `128..=187` and byte-aligning `arg_mask` for `k >= 5` inside `tokens` to preserve `zstd` LZ77 phrase matching). Segments with unreachable dead objects automatically fall back per-segment to Post-Order `s13`.
   - Propagates `(spine_head, spine_depth)` across shared partial applications with dedicated `sp_fn` and `sp_arg` (`SPINE_K = 4`) predictors, cutting `ptr_app_fn + tail` by ~16.8% on giant AST proofs.
   - Replaces `zstd` on `STREAM_SHARED_BITS` with a zero-dependency **64-bit adaptive Binary Range Coder** (16,384 contexts), shrinking `shared_bits` by **46.2%** while marking the stream raw in `raw_stream_mask` (zero double-compression overhead).
   - Builds on `s12` (`v0.3.0`): 1-byte `t0 → MRU-64 → t1 → miss` coding, 29 split lead/tail streams (`ptr_app_fn_tail`, `ptr_app_arg_tail`, `ptr_other_tail`), and asymmetric `zstd:9` boost on compact AST streams at default level (`4..=8`).
   - Legacy `--mode s12` (`v0.3.0`), `--mode s11` (`v0.1.0`/`v0.2.0`), and `--mode s4` remain 100% wire-compatible.
5. **Per-stream compression**: Each of the 29 (`s13`/`s12`) or 26 (`s11`/`s4`) columnar streams is compressed independently (with a `raw_stream_mask` bitmask so tiny, incompressible, or already range-coded streams remain raw).
6. **External pointer dedup & `--ref` context**: Standalone `.olean.private` files deduplicate external pointers into a sorted delta table; passing `--ref Foo.olean --ref Foo.olean.server` restores full cross-segment hash prediction while keeping each archive separate.
7. **Adaptive bounded-memory `mpz` codec (`FLAG_MPZ_ADAPTIVE`)**: Computational Lean proofs with huge `Nat` (`TAG_MPZ`) payloads (Kronecker-packed polynomials, fixed-bit-width tables, sparse bit-banks, or high-entropy arithmetic products) are encoded in 512 KiB chunks directly from the input slice (no whole-file `mpz` copy, sparse address index for giant segments, streaming file output). Each chunk races `AllZero`, runtime-dispatched **AVX2** cache-tiled `BitPlane(B)` / `GrayBitPlane(B)` / selective `SelGrayBitPlane(B)`, **Pcodec (`pco 0.4` `u64`/`i64`, `v0.4.0`)**, per-plane **`BackendBitSplit(B)`** (`v0.4.0`, verified ≥99% incompressible raw planes), high-entropy zero-copy `Raw` passthrough, and plain backend compression, strictly picking the smallest exact representation. Normal AST `.olean` files without large `mpz` payloads keep `FLAG_MPZ_ADAPTIVE = 0`.
8. **Intra-file parallelism, pass fusion & streaming low-RAM decode (`v0.3.0+`)**:
   - Single-file `compress`, `decompress`, `verify`, and `bench` parallelize across `512 KiB` `mpz` chunks (reusing persistent worker ZSTD contexts across all `mpz` objects), multi-stream `zstd` encode/decode, and overlapped `SHA-256` + transform (directory batch mode keeps `threads=1` per file to avoid oversubscription).
   - Fused single-pass `scan + DFS stack + ref-count` eliminates Pass 1b on AST segments; read-only Unix `mmap` (`>= 1 MiB`) and append-only `SegmentSink` streaming decode/verify cut `927 MiB` decompress/verify peak RSS by **65%–92%** (to `~8–32 MiB` anonymous heap).
9. **Columnar stream-transposed solid archive (`.olnzpack`, `OLZP\x01`, `v0.4.0`)**: Packs entire `.olean` directory trees into bucketed solid archives (default 128 modules/bucket) by concatenating homogeneous transformed streams (`tokens`, `ptr_*`, `str_bytes`, …) across modules for cross-module LZ77/dictionary sharing. Features an O(1) 24-byte footer index, per-file SHA-256 verification, path-traversal guards, and fast `--filter <prefix>` selective bucket unpacking.
10. **Hardened bit-exact safety**: Zero-overhead exception escape stream (`exc_bits`/`exc_bytes`, empty unless triggered) preserves any non-standard `m_rc`, `cs_sz`, `other`, `str_len`, non-NUL/non-UTF-8 string, `mpz.d`, or non-zero padding. Unsupported versions (e.g. future `.olean` v3), unaligned files, or non-shrinking inputs automatically fall back to raw compressed frames. Decoding enforces strict bounds, header SHA-256 tag (4B), per-segment SHA-256, and a configurable `--max-size` limit (default 16 GiB).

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

# Compatibility modes for older decoders (--mode s12 for v0.3, --mode s11 for v0.1/v0.2), simpler mode (--fast / --mode s4), or higher level
oleanz compress Lemmas.olean --mode s12
oleanz compress Lemmas.olean --mode s11
oleanz compress Lemmas.olean --fast -l 4
oleanz compress Lemmas.olean -l 12 -j 8
oleanz compress Lemmas.olean --backend xz -l 6   # requires --features xz

# Columnar stream-transposed solid archive (.olnzpack) for multi-module libraries / caches
oleanz pack lib/lean -o lib.olnzpack -l 9 --bucket-size 128 -j 8
oleanz pack lib/lean -o lib.olnzpack --backend xz -l 6 -j 8   # requires --features xz
oleanz unpack lib.olnzpack -o restored_lib -j 8
oleanz unpack lib.olnzpack -o subset_lib --filter Basic       # selective bucket extraction

# Inspect metadata / stream breakdown, verify checksums (supports both .oleanz and .olnzpack), or benchmark
oleanz info Lemmas.oleanz
oleanz info lib.olnzpack
oleanz verify Lemmas.oleanz
oleanz verify lib.olnzpack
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

### Large Computational `mpz` `.olean` & Mathlib Benchmarks (`v0.2.0`)

Tested on **944 real production Goldbach CI `.olean` files (`145,779 MiB` / `142.36 GiB` raw, heavily dominated by 50–928 MiB `TAG_MPZ` payloads)** and **Mathlib `Algebra/Group` (163 modules / 489 3-part files, `79.59 MiB` raw)** on x86_64 with SHA-NI (100% SHA-256 bit-exact, 0 fallbacks):

- **Full 944-file `mpz`-heavy corpus (`142.36 GiB` raw)**:
  - Raw `zstd -4`: `49,919.45 MiB` (`2.92×`, `c=203.5 MB/s`, `d=635.8 MB/s`)
  - **`oleanz v0.2.0` (`s11 zstd -4`)**: **`44,000.50 MiB` (`3.31×`, `-5,919 MiB` / `-11.9%` smaller than `zstd -4`, `c=172.0 MB/s`, `d=251.8 MB/s` incl. SHA-256)**
- **Representative giant `>=50 MiB` `mpz` `.olean`s (`v0.1.0` vs `v0.2.0`)**:

| Module | Raw | Raw `zstd -4` | `v0.1.0` (size / enc / RSS) | **`v0.2.0` (size / vs `zstd-4` / enc / RSS)** |
|---|---:|---:|---|---|
| `Q37Powers` (`mpz` mixed 26b + high-entropy) | `927.6 MiB` | `492.2 MiB` (`3.4s`) | `492.0 MiB` / `11.8s` / `4,757 MiB` | **`487.0 MiB` (`-1.1%`) / `5.0s` / `1,422 MiB` (`-70%` RSS)** |
| `Q36FacA` (signed 24b Kronecker `mpz`) | `711.1 MiB` | `234.5 MiB` (`5.3s`) | `233.3 MiB` / `7.9s` / `1,894 MiB` | **`204.3 MiB` (`-12.9%`) / `4.8s` / `922 MiB` (`-51%` RSS)** |
| `Q44Blocks` (25b Kronecker `mpz`) | `439.9 MiB` | `25.8 MiB` (`0.9s`) | `25.3 MiB` / `2.0s` / `934 MiB` | **`18.1 MiB` (`-29.8%`) / `2.0s` / `469 MiB` (`-50%` RSS)** |
| `N101G` (30b Kronecker `mpz`) | `133.4 MiB` | `42.1 MiB` (`1.0s`) | `42.0 MiB` / `1.3s` / `356 MiB` | **`30.4 MiB` (`-27.7%`) / `1.1s` / `170 MiB` (`-52%` RSS)** |
| `Sources112` (24b/96b `mpz`) | `59.1 MiB` | `6.2 MiB` (`0.2s`) | `5.6 MiB` / `0.3s` / `134 MiB` | **`4.1 MiB` (`-34.1%`) / `0.5s` / `71 MiB` (`-47%` RSS)** |
| `Mathlib/Algebra/Group` (163 mods / 489 3-part) | `79.6 MiB` | `24.3 MiB` (`3.27×`) | — | **`4.48 MiB` (`17.76×`, `5.43×` smaller than `zstd -4`)** |

### `v0.3.0` (`s12` + Intra-File Parallelism + Streaming Decode) vs `v0.2.0` vs `zstd -4`

Measured on x86_64 with SHA-NI (100% SHA-256 bit-exact, bidirectional `v0.2.0 ↔ v0.3.0` verified):

| Target | Raw | Raw `zstd -4` (1t) | `v0.2.0 s11` (1t) | **`v0.3.0 s12` (`-j 8`)** |
|---|---:|---|---|---|
| Giant AST `.olean` | `144.26 MiB` | `48.36 MiB` (`2.98×`) | `6.78 MiB` (`21.27×`, `91 MB/s`) | **`6.04 MiB` (`23.87×`, `-10.9%` vs v0.2, `8.01×` smaller than `z4`, `116 MB/s`)** |
| Medium AST `.olean` | `34.78 MiB` | `11.54 MiB` (`3.02×`) | `1.68 MiB` (`20.71×`, `103 MB/s`) | **`1.49 MiB` (`23.35×`, `-11.3%` vs v0.2, `125 MB/s`)** |
| `Mathlib/Algebra/Group` (489 files) | `79.59 MiB` | `24.33 MiB` (`3.27×`) | `4.48 MiB` (`17.76×`, `0.29s`) | **`4.27 MiB` (`18.65×`, `-4.7%` vs v0.2, `5.70×` smaller than `z4`, `0.21s`)** |
| Mixed Kronecker `mpz` (`e155a219`) | `144.85 MiB` | `8.87 MiB` (`0.30s`) | `6.93 MiB` (`0.72s` enc / `156M` dec RSS) | **`6.32 MiB` (`22.91×`, `-8.8%` vs v0.2, `0.19s` enc / `26.8M` dec RSS)** |
| Giant `mpz` (`2376e55d`) | `710.47 MiB` | `249.12 MiB` (`1.61s`) | `242.15 MiB` (`3.31s` enc / `957M` dec RSS) | **`241.24 MiB` (`0.94s` enc / `0.88s` ver `807 MB/s` / `274M` dec RSS)** |
| Giant `mpz` (`165d5da0`, 312 MPZs) | `927.65 MiB` | `492.18 MiB` (`3.34s`) | `486.97 MiB` (`4.96s` enc / `1,419M` dec RSS) | **`485.92 MiB` (`1.76s` enc / `1.39s` ver `667 MB/s` / `494M` dec RSS*)** |

*\* On Unix, `Max RSS` includes read-only `mmap` file-backed page cache (`~486 MiB` of the `.oleanz` file on `927 MiB` decode); anonymous heap allocation during streaming decode/verify is `< 32 MiB`.*

### `v0.4.0` (`s13` Pre-Order `SPINE` + Range Coder + PCO/AVX2/BitSplit + `.olnzpack`) vs `v0.3.0` vs `v0.2.0` vs `zstd -4`

Measured on x86_64 with AVX2 + SHA-NI (`-j 8`, 100% SHA-256 bit-exact across all 6 corpora, bidirectional `v0.3.0 ↔ v0.4.0` compatibility verified):

| Target | Raw | Raw `zstd -4` | `v0.2 s11` | `v0.3 s12` | **`v0.4 s13` (default)** | Gain vs `s12` / Notes |
|---|---:|---:|---:|---:|---:|---|
| Giant AST `.olean` (`Today_144M`) | `144.26 MiB` | `48.36 MiB` (`2.98×`) | `6.78 MiB` (`21.27×`) | `6.04 MiB` (`23.87×`) | **`5.55 MiB` (`25.99×`)** | **`-8.14%` (`-516 KiB`), `8.71×` smaller than `z4`** (`d=123.7 MB/s`) |
| Medium AST `.olean` (`Today_35M`) | `34.78 MiB` | `11.54 MiB` (`3.02×`) | `1.68 MiB` (`20.71×`) | `1.49 MiB` (`23.35×`) | **`1.38 MiB` (`25.25×`)** | **`-7.53%` (`-118 KiB`), `8.37×` smaller than `z4`** (`d=127.8 MB/s`) |
| `Mathlib/Algebra/Group` (163 mods / 489 files) | `79.59 MiB` | `24.33 MiB` (`3.27×`) | `4.48 MiB` (`17.76×`) | `4.27 MiB` (`18.65×`) | **`4.23 MiB` (`18.80×`)** | Per-module (`5.75×` smaller than `z4`, `d=137.4 MB/s`) |
| ↳ `.olnzpack` (`s13 zstd:9`, bucket=128) | `79.59 MiB` | `24.33 MiB` (`3.27×`) | — | — | **`4.04 MiB` (`19.68×`)** | **`-5.3%` vs `s12`**, pack `0.77s`, full unpack `0.49s`, `--filter Basic` **`0.03s`** |
| ↳ `.olnzpack` (`s13 zstd:19`, bucket=128) | `79.59 MiB` | `24.33 MiB` (`3.27×`) | — | — | **`3.77 MiB` (`21.11×`)** | **`-11.7%` vs `s12`** (pack `2.66s`) |
| ↳ `.olnzpack` (`s13 xz:6`, bucket=128) | `79.59 MiB` | `24.33 MiB` (`3.27×`) | — | — | **`3.64 MiB` (`21.85×`)** | **`-14.8%` vs `s12`**, **`6.68×` smaller than `z4`** (pack `3.11s`) |
| Mixed Kronecker `mpz` (`e155a219`) | `144.85 MiB` | `8.88 MiB` (`16.31×`) | `6.93 MiB` (`20.90×`) | `6.32 MiB` (`22.91×`) | **`6.28 MiB` (`23.08×`)** | **`-0.7%`** (`dec 0.33s` / `37.0 MiB` RSS) |
| Giant `mpz` (`2376e55d`) | `710.47 MiB` | `249.12 MiB` (`2.85×`) | `242.15 MiB` (`2.93×`) | `241.24 MiB` (`2.95×`) | **`240.64 MiB` (`2.95×`)** | **`-0.60 MiB`** (`enc 0.94s` / `dec 1.30s` / `290.8 MiB` RSS) |
| Giant `mpz` (`165d5da0`, 312 MPZs) | `927.65 MiB` | `492.18 MiB` (`1.88×`) | `486.97 MiB` (`1.90×`) | `485.92 MiB` (`1.91×`) | **`482.59 MiB` (`1.92×`)** | **`-3.33 MiB`** (`dec 1.92s` / `509.4 MiB` RSS) |

Key stream wins on `Today_144M` (`s12 → s13`): `shared_bits` `344.6 KiB → 185.5 KiB` (**`-46.2%`** via 64-bit range coder), `ptr_app_fn + tail` `1,826.3 KiB → 1,519.5 KiB` (**`-16.8%`** via `SPINE` + pre-order predictor), and `tokens` `851.0 KiB → 805.1 KiB` (**`-5.4%`**, raw tokens halved `4.61 MB → 2.40 MB`).

## Archive Format (`OLNZ\x01` & `OLZP\x01`)

```text
Single-module archive (OLNZ\x01):
magic[4] = "OLNZ" | version[1] = 1 | mode[1] (0=raw,1=s11,2=s4,3=s12,4=s13) | backend[1] (0=none,1=zstd,2=xz) | flags[1]
  flags: bit 0 = HAS_EXCEPTIONS, bit 1 = PER_STREAM, bit 2 = MPZ_ADAPTIVE (v0.2.0+)
n_refs: uleb | (orig_len: uleb, sha256[32]) * n_refs
n_segs: uleb | (kind[1], orig_len: uleb, sha256[32]) * n_segs
header_sha256_prefix[4]
payload:
  - mode 0 (raw):     comp_len: uleb | bytes[comp_len]
  - mode 1/2:         n_streams[1]=26 | raw_stream_mask[4 LE] | orig_len[26] | comp_len[26] | stream_bytes...
  - mode 3/4 (s12/13):n_streams[1]=29 | raw_stream_mask[4 LE] | orig_len[29] | comp_len[29] | stream_bytes...
    (in s13, stream 13 [shared_bits] is 64-bit binary range-coded and marked raw in raw_stream_mask;
     when MPZ_ADAPTIVE is set, stream 22 is marked raw and self-framed per 512 KiB chunk:
     0=RAW, 1=ALL_ZERO, 2=BACKEND_PLAIN, 3=BITPLANE(B)+BACKEND, 4=GRAY_BITPLANE(B)+BACKEND,
     5=SEL_GRAY_BITPLANE(B, mask)+BACKEND [s12+], 6=PCO(u64|i64) [s13+],
     7=BACKEND_BITSPLIT(B, raw_mask)+BACKEND [s13+])

Solid multi-module pack (OLZP\x01, .olnzpack):
magic[4] = "OLZP" | version[1] = 1 | mode[1] | backend[1] | flags[1] | n_buckets: uleb | n_modules: uleb
bucket_payload[0..n_buckets]   # each bucket stores concatenated per-stream payloads across up to bucket_size modules
compressed_index               # bucket offsets/lens, module paths, per-segment lengths/sha256, per-module stream slice lengths
footer[24]: index_offset[8 LE] | index_orig_len[4 LE] | index_comp_len[4 LE] | index_sha256_prefix[4] | magic[4]="PZLO"
```

Note: If a `--ref` compression falls back to `mode 0` (raw), `n_refs` is written as `0`; decompressing a raw fallback accepts either empty or supplied `--ref` arguments.

## Known Limitations

- **Standalone `.olean.private` without `--ref`** drops from ~19.7× to ~4.25× because cross-region references into `.olean`/`.server` break bottom-up hash chaining. Always bundle all 3 parts or pass `--ref`.
- **Lean 4 `.olean` v1** (pre-4.22) header parsing is implemented but has only been tested synthetically; all real-world tests above are `.olean` v2 (Lean 4.29.1 and 4.36.0).
