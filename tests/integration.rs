use oleanz::{
    compress_segments, decompress_segments, decompress_segments_to_writers, inspect,
    inspect_header, inspect_pack, pack_modules_to_writer, unpack_modules, verify, verify_pack,
    verify_with_opts, ArchiveMode, Backend, CompressOptions, DecompressOptions, Error,
    PackModuleInput, PackOptions, SegmentInput, SegmentKind, TransformMode, MAGIC,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Build a minimal valid Lean 4 `.olean` v2 binary with synthetic objects
/// (strings, Names, Levels, Exprs, arrays, scalar arrays, mpz, thunk) so unit
/// tests work offline without an external corpus.
fn make_synthetic_olean(base_addr: u64, gmp: bool) -> (Vec<u8>, u64) {
    let mut b = Vec::new();
    // 88-byte v2 header
    b.extend_from_slice(b"olean");
    b.push(2); // version
    b.push(u8::from(gmp)); // flags
    b.extend_from_slice(&[0u8; 33]); // lean_version
    b.extend_from_slice(&[b'a'; 40]); // git_hash
    b.extend_from_slice(&base_addr.to_le_bytes());
    let root_off = b.len();
    b.extend_from_slice(&0u64.to_le_bytes()); // root_ptr placeholder

    let push_pad = |buf: &mut Vec<u8>| {
        while buf.len() & 7 != 0 {
            buf.push(0);
        }
    };

    // obj 0: LeanString "Nat" (ASCII)
    let str_nat = base_addr + b.len() as u64;
    b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 249]);
    b.extend_from_slice(&4u64.to_le_bytes()); // size incl NUL
    b.extend_from_slice(&4u64.to_le_bytes()); // cap
    b.extend_from_slice(&3u64.to_le_bytes()); // chars
    b.extend_from_slice(b"Nat\0");
    push_pad(&mut b);

    // obj 1: LeanString with UTF-8 "αβ" (4 bytes, 2 chars)
    let str_utf8 = base_addr + b.len() as u64;
    let s = "αβ".as_bytes();
    b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 249]);
    b.extend_from_slice(&((s.len() + 1) as u64).to_le_bytes());
    b.extend_from_slice(&((s.len() + 1) as u64).to_le_bytes());
    b.extend_from_slice(&2u64.to_le_bytes());
    b.extend_from_slice(s);
    b.push(0);
    push_pad(&mut b);

    // obj 2: LeanScalarArray (elem_sz = 1, 5 bytes)
    let sarr = base_addr + b.len() as u64;
    b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 248]);
    b.extend_from_slice(&5u64.to_le_bytes());
    b.extend_from_slice(&5u64.to_le_bytes());
    b.extend_from_slice(&[10, 20, 30, 40, 50]);
    push_pad(&mut b);

    // obj 3: LeanMPZ (1 limb)
    let mpz = base_addr + b.len() as u64;
    let limb_bytes = if gmp { 8 } else { 4 };
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&((24 + limb_bytes) as u16).to_le_bytes());
    b.push(0);
    b.push(250);
    if gmp {
        b.extend_from_slice(&1i32.to_le_bytes()); // alloc
        b.extend_from_slice(&1i32.to_le_bytes()); // size
        b.extend_from_slice(&(mpz + 24).to_le_bytes());
        b.extend_from_slice(&42u64.to_le_bytes());
    } else {
        b.extend_from_slice(&[0, 0, 0, 0]); // sign = +
        b.extend_from_slice(&1u32.to_le_bytes()); // size
        b.extend_from_slice(&(mpz + 24).to_le_bytes());
        b.extend_from_slice(&42u32.to_le_bytes());
    }
    push_pad(&mut b);

    // obj 4: Name.str (anonymous, "Nat") with intentionally mismatched hash -> tests pred fallback!
    let name_bad = base_addr + b.len() as u64;
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.push(2);
    b.push(1);
    b.extend_from_slice(&1u64.to_le_bytes()); // scalar 0
    b.extend_from_slice(&str_nat.to_le_bytes());
    b.extend_from_slice(&0xdead_beef_cafe_babeu64.to_le_bytes());

    // obj 5: Expr.app (5, 2, 8) repeated to exercise hot table & MRU
    let mut prev = name_bad;
    for k in 0..30u64 {
        let cur = base_addr + b.len() as u64;
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&32u16.to_le_bytes());
        b.push(2);
        b.push(5);
        b.extend_from_slice(&prev.to_le_bytes());
        let arg = if k % 3 == 0 {
            str_nat
        } else if k % 3 == 1 {
            str_utf8
        } else {
            ((k % 12) << 1) | 1
        };
        b.extend_from_slice(&arg.to_le_bytes());
        b.extend_from_slice(&(k.wrapping_mul(1315423911)).to_le_bytes());
        prev = cur;
    }

    // obj N: LeanThunk (tag 251, verbatim other_obj, 24 bytes)
    let thunk = base_addr + b.len() as u64;
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.push(0);
    b.push(251);
    b.extend_from_slice(&prev.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());

    // Root: LeanArray referencing all top objects
    let root = base_addr + b.len() as u64;
    let elems = [str_nat, str_utf8, sarr, mpz, prev, thunk, (999u64 << 1) | 1];
    b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 246]);
    b.extend_from_slice(&(elems.len() as u64).to_le_bytes());
    b.extend_from_slice(&(elems.len() as u64).to_le_bytes());
    for e in elems {
        b.extend_from_slice(&e.to_le_bytes());
    }

    b[root_off..root_off + 8].copy_from_slice(&root.to_le_bytes());
    (b, root)
}

#[test]
fn roundtrip_synthetic_s13_s12_s11_s4_and_raw_backend() {
    for gmp in [true, false] {
        let (raw, _) = make_synthetic_olean(0x1_0000_0000, gmp);
        for mode in [
            TransformMode::S13,
            TransformMode::S12,
            TransformMode::S11,
            TransformMode::S4,
        ] {
            for backend in [Backend::Zstd, Backend::None] {
                let arch = compress_segments(
                    &[SegmentInput {
                        kind: SegmentKind::Olean,
                        data: &raw,
                    }],
                    &[],
                    CompressOptions {
                        mode,
                        backend,
                        level: 4,
                        threads: 1,
                    },
                )
                .unwrap();
                let info = verify(&arch, &[], 64 * 1024 * 1024).unwrap();
                assert_eq!(info.total_orig_bytes as usize, raw.len());
                let dec = decompress_segments(&arch, &[], DecompressOptions::default()).unwrap();
                assert_eq!(dec.len(), 1);
                assert_eq!(dec[0].data, raw);
            }
        }
    }
}

#[test]
fn roundtrip_exceptions_nonstandard_headers_padding_non_utf8_mpz() {
    let (mut raw, _) = make_synthetic_olean(0x2_0000_0000, true);
    // 1. Mutate LeanString "Nat" (at offset 96): non-zero rc, wrong cs_sz, wrong char count, non-NUL, non-zero pad
    raw[96] = 0x7f; // rc != 0
    raw[100] = 9; // cs_sz != 1
    raw[102] = 3; // other != 0
    raw[120] = 99; // chars != 3
    raw[131] = b'X'; // non-NUL terminator
    raw[132] = 0xab; // non-zero alignment padding
    raw[135] = 0xcd;

    // 2. Mutate UTF-8 string (offset 136) into invalid UTF-8 bytes
    assert_eq!(raw[136 + 7], 249);
    raw[136 + 32] = 0xff;
    raw[136 + 33] = 0xfe;

    // 3. Mutate scalar array (offset 176) padding + rc
    assert_eq!(raw[176 + 7], 248);
    raw[176 + 1] = 0x33;
    raw[176 + 29] = 0x55; // non-zero pad

    // 4. Mutate MPZ (offset 208) d_ptr and rc
    assert_eq!(raw[208 + 7], 250);
    raw[208 + 2] = 0x11;
    raw[208 + 16] ^= 0x08; // non-standard d_ptr

    // Pad with repeated clones to force S11 instead of tiny-file raw fallback
    let (big, _) = make_synthetic_olean(0x3_0000_0000, true);
    let mut padded = raw.clone();
    // Append a 20 KiB scalar array (all zeros -> huge ratio, keeps S11)
    let sa_off = padded.len();
    padded.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 248]);
    padded.extend_from_slice(&20_000u64.to_le_bytes());
    padded.extend_from_slice(&20_000u64.to_le_bytes());
    padded.resize(sa_off + 24 + 20_000, 0);
    let _ = big;

    for (mode, expected_amode) in [
        (TransformMode::S13, ArchiveMode::S13),
        (TransformMode::S12, ArchiveMode::S12),
        (TransformMode::S11, ArchiveMode::S11),
    ] {
        let arch = compress_segments(
            &[SegmentInput {
                kind: SegmentKind::Olean,
                data: &padded,
            }],
            &[],
            CompressOptions {
                mode,
                ..CompressOptions::default()
            },
        )
        .unwrap();
        let info = inspect(&arch).unwrap();
        assert_eq!(info.mode, expected_amode);
        assert!(info.has_exceptions, "expected exception stream to activate");
        let dec = decompress_segments(&arch, &[], DecompressOptions::default()).unwrap();
        assert_eq!(dec[0].data, padded);
    }
}

#[test]
fn roundtrip_ref_context_and_external_pointer_dedup() {
    let (parent, parent_root) = make_synthetic_olean(0x10_0000_0000, true);
    // Child segment pointing repeatedly into `parent_root`
    let child_base = 0x20_0000_0000u64;
    let mut child = Vec::new();
    child.extend_from_slice(b"olean");
    child.push(2);
    child.push(1);
    child.extend_from_slice(&[0u8; 33]);
    child.extend_from_slice(&[b'b'; 40]);
    child.extend_from_slice(&child_base.to_le_bytes());
    let root_off = child.len();
    child.extend_from_slice(&0u64.to_le_bytes());
    let mut prev = parent_root;
    for k in 0..800u64 {
        let cur = child_base + child.len() as u64;
        child.extend_from_slice(&0u32.to_le_bytes());
        child.extend_from_slice(&32u16.to_le_bytes());
        child.push(2);
        child.push(5);
        child.extend_from_slice(&prev.to_le_bytes());
        child.extend_from_slice(&parent_root.to_le_bytes());
        child.extend_from_slice(&(k & 0xff).to_le_bytes());
        prev = cur;
    }
    child[root_off..root_off + 8].copy_from_slice(&prev.to_le_bytes());

    // 1. With --ref parent
    let with_ref = compress_segments(
        &[SegmentInput {
            kind: SegmentKind::Private,
            data: &child,
        }],
        &[&parent],
        CompressOptions::default(),
    )
    .unwrap();
    let info = inspect(&with_ref).unwrap();
    assert_eq!(info.refs.len(), 1);
    assert_eq!(info.mode, ArchiveMode::S13);

    // Missing ref fails
    assert!(decompress_segments(&with_ref, &[], DecompressOptions::default()).is_err());
    // Wrong ref fails
    let mut bad_parent = parent.clone();
    bad_parent[10] ^= 1;
    assert!(matches!(
        decompress_segments(&with_ref, &[&bad_parent], DecompressOptions::default()),
        Err(Error::RefMismatch { index: 0, .. })
    ));
    // Correct ref succeeds bit-exact
    let dec = decompress_segments(&with_ref, &[&parent], DecompressOptions::default()).unwrap();
    assert_eq!(dec[0].data, child);

    // 2. Standalone without --ref (exercises external pointer dedup table!)
    let standalone = compress_segments(
        &[SegmentInput {
            kind: SegmentKind::Private,
            data: &child,
        }],
        &[],
        CompressOptions::default(),
    )
    .unwrap();
    let dec2 = decompress_segments(&standalone, &[], DecompressOptions::default()).unwrap();
    assert_eq!(dec2[0].data, child);
}

#[test]
fn fallback_for_arbitrary_bytes_and_olean_v3_and_bad_cap() {
    let inputs: Vec<Vec<u8>> = vec![
        b"hello world, not an olean".to_vec(),
        vec![0u8; 7], // non-8-byte aligned
        {
            let mut v = vec![0u8; 128];
            v[..5].copy_from_slice(b"olean");
            v[5] = 3; // unsupported v3
            v
        },
        {
            // cap != size on string -> clean raw fallback
            let (mut v, _) = make_synthetic_olean(0x1000_0000, true);
            v[96 + 16] = 99;
            v
        },
    ];
    for data in inputs {
        let arch = compress_segments(
            &[SegmentInput {
                kind: SegmentKind::Other,
                data: &data,
            }],
            &[],
            CompressOptions::default(),
        )
        .unwrap();
        let info = inspect(&arch).unwrap();
        assert_eq!(info.mode, ArchiveMode::RawFallback);
        let dec = decompress_segments(&arch, &[], DecompressOptions::default()).unwrap();
        assert_eq!(dec[0].data, data);
    }
}

#[test]
fn reject_corrupt_truncated_bitflip_and_oversized_archives() {
    let (mut raw, _) = make_synthetic_olean(0x4_0000_0000, true);
    let sa_off = raw.len();
    raw.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 248]);
    raw.extend_from_slice(&16_384u64.to_le_bytes());
    raw.extend_from_slice(&16_384u64.to_le_bytes());
    raw.resize(sa_off + 24 + 16_384, 0);

    let arch = compress_segments(
        &[SegmentInput {
            kind: SegmentKind::Olean,
            data: &raw,
        }],
        &[],
        CompressOptions::default(),
    )
    .unwrap();

    // Every single truncation fails cleanly (no panic)
    for cut in 0..arch.len() {
        assert!(
            decompress_segments(&arch[..cut], &[], DecompressOptions::default()).is_err(),
            "truncation at {cut} unexpectedly succeeded"
        );
    }

    // Trailing byte fails
    let mut with_tail = arch.clone();
    with_tail.push(0);
    assert!(matches!(
        decompress_segments(&with_tail, &[], DecompressOptions::default()),
        Err(Error::TrailingBytes(1))
    ));

    // Bit flips across the entire archive never panic and never emit corrupted bytes;
    // any rare accepted flip (e.g. an unreferenced trailing shared_bits flag or unused zstd bit)
    // must still decode bit-identically and pass SHA-256.
    for i in 0..arch.len() {
        let mut flipped = arch.clone();
        flipped[i] ^= 0x01;
        match decompress_segments(&flipped, &[], DecompressOptions::default()) {
            Err(_) => {}
            Ok(dec) => {
                assert_eq!(dec[0].data, raw, "bit flip at byte {i} produced corrupt output!");
                eprintln!("note: benign bit flip at byte {i}/{} decoded identically", arch.len());
                // Must only ever occur in payload, never in the 4-byte-checksummed header.
                assert!(i >= 51, "header bit flip at byte {i} bypassed header checksum!");
            }
        }
    }

    // Max expanded size enforced
    assert!(matches!(
        decompress_segments(
            &arch,
            &[],
            DecompressOptions {
                max_expanded_bytes: 1024,
                verify_checksum: true,
                threads: 1,
            }
        ),
        Err(Error::SizeLimitExceeded { .. })
    ));

    // Forged 100-byte archive claiming 16 GiB raw-fallback never OOMs or succeeds
    let mut bomb = Vec::new();
    bomb.extend_from_slice(MAGIC);
    bomb.push(1); // version
    bomb.push(0); // RawFallback
    bomb.push(1); // Zstd
    bomb.push(0); // flags
    bomb.push(0); // n_refs
    bomb.push(1); // n_segs
    bomb.push(0); // kind
    // 16 GiB - 1 in uleb128
    let mut v = (16u64 << 30) - 1;
    while v >= 0x80 {
        bomb.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    bomb.push(v as u8);
    bomb.extend_from_slice(&[0u8; 32]); // fake sha256
    let btag = oleanz::sha256_bytes(&bomb);
    bomb.extend_from_slice(&btag[..4]);
    bomb.push(4); // comp_len = 4
    bomb.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd]); // truncated zstd frame
    assert!(matches!(
        decompress_segments(&bomb, &[], DecompressOptions::default()),
        Err(Error::Codec(_)) | Err(Error::CorruptData(_))
    ));

    // Forged S11 header claiming 16 GiB segment with tiny token stream never OOMs
    let mut bomb2 = Vec::new();
    bomb2.extend_from_slice(MAGIC);
    bomb2.extend_from_slice(&[1, 1, 0, 2, 0, 1, 0]);
    let mut v = 16u64 << 30;
    while v >= 0x80 {
        bomb2.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    bomb2.push(v as u8);
    bomb2.extend_from_slice(&[0u8; 32]);
    bomb2.push(26); // n_streams
    bomb2.extend_from_slice(&0xffff_ffffu32.to_le_bytes()); // reserved bits set!
    assert!(decompress_segments(&bomb2, &[], DecompressOptions::default()).is_err());

    // Forged S11 archive with valid header checksum claiming 16 GiB segment & huge array (no OOM)
    let mut bomb3 = Vec::new();
    bomb3.extend_from_slice(MAGIC);
    bomb3.extend_from_slice(&[1, 1, 0, 2, 0, 1, 0]);
    let mut v = 16u64 << 30;
    while v >= 0x80 {
        bomb3.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    bomb3.push(v as u8);
    bomb3.extend_from_slice(&[0u8; 32]);
    let tag = oleanz::sha256_bytes(&bomb3);
    bomb3.extend_from_slice(&tag[..4]);
    bomb3.push(26); // n_streams
    let all_raw = (1u32 << 0) | (1u32 << 1) | (1u32 << 13) | (1u32 << 18);
    bomb3.extend_from_slice(&all_raw.to_le_bytes());
    let mut meta = vec![88u8];
    let mut oh = vec![0u8; 96];
    oh[..5].copy_from_slice(b"olean");
    oh[5] = 2;
    meta.extend_from_slice(&oh);
    meta.push(1); // obj_count = 1
    meta.extend_from_slice(&[0, 0, 0, 0]); // ext=0, t0=0, t1=0, nshapes=0
    let tokens = vec![246u8]; // TAG_ARRAY
    let arr_lens = vec![0x80, 0x80, 0x80, 0x80, 0x07]; // ~1.8e9 elems
    let mut streams: Vec<Vec<u8>> = vec![Vec::new(); 26];
    streams[0] = meta;
    streams[1] = tokens;
    streams[18] = arr_lens;
    streams[13] = vec![0]; // shared_bits
    for s in &streams {
        bomb3.push(s.len() as u8);
    }
    for s in &streams {
        bomb3.push(s.len() as u8);
    }
    for s in &streams {
        bomb3.extend_from_slice(s);
    }
    assert!(matches!(
        decompress_segments(&bomb3, &[], DecompressOptions::default()),
        Err(Error::CorruptData(_))
    ));
}

#[test]
fn cli_end_to_end_bundle_and_ref() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_oleanz"));
    let tmp = std::env::temp_dir().join(format!("oleanz_cli_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let (p0, r0) = make_synthetic_olean(0x100_0000_0000, true);
    let (p1, _) = make_synthetic_olean(0x200_0000_0000, true);
    let (mut p2, _) = make_synthetic_olean(0x300_0000_0000, true);
    p2[88..96].copy_from_slice(&r0.to_le_bytes());

    let f0 = tmp.join("Demo.olean");
    let f1 = tmp.join("Demo.olean.server");
    let f2 = tmp.join("Demo.olean.private");
    fs::write(&f0, &p0).unwrap();
    fs::write(&f1, &p1).unwrap();
    fs::write(&f2, &p2).unwrap();

    let arch = tmp.join("Demo.oleanz");
    let st = Command::new(&bin)
        .args(["compress", f0.to_str().unwrap(), "-o", arch.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success());

    let st = Command::new(&bin)
        .args(["verify", arch.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success());

    let out_dir = tmp.join("out");
    fs::create_dir_all(&out_dir).unwrap();
    let st = Command::new(&bin)
        .args([
            "decompress",
            arch.to_str().unwrap(),
            "-o",
            out_dir.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    assert_eq!(fs::read(out_dir.join("Demo.olean")).unwrap(), p0);
    assert_eq!(fs::read(out_dir.join("Demo.olean.server")).unwrap(), p1);
    assert_eq!(fs::read(out_dir.join("Demo.olean.private")).unwrap(), p2);

    // Directory batch compress & decompress
    let batch_in = tmp.join("batch_in/Pkg");
    let batch_z = tmp.join("batch_z");
    let batch_out = tmp.join("batch_out");
    fs::create_dir_all(&batch_in).unwrap();
    fs::write(batch_in.join("Mod.olean"), &p0).unwrap();
    fs::write(batch_in.join("Mod.olean.server"), &p1).unwrap();
    fs::write(batch_in.join("Mod.olean.private"), &p2).unwrap();
    let st = Command::new(&bin)
        .args([
            "compress",
            tmp.join("batch_in").to_str().unwrap(),
            "-o",
            batch_z.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let st = Command::new(&bin)
        .args([
            "decompress",
            batch_z.to_str().unwrap(),
            "-o",
            batch_out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    assert_eq!(fs::read(batch_out.join("Pkg/Mod.olean")).unwrap(), p0);
    assert_eq!(fs::read(batch_out.join("Pkg/Mod.olean.server")).unwrap(), p1);
    assert_eq!(fs::read(batch_out.join("Pkg/Mod.olean.private")).unwrap(), p2);

    // Without --force, decompressing again fails
    let st = Command::new(&bin)
        .args([
            "decompress",
            arch.to_str().unwrap(),
            "-o",
            out_dir.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(!st.success());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn roundtrip_adaptive_mpz_kronecker_zero_raw_and_corrupt_guards() {
    // Build a synthetic v2 GMP .olean with:
    //  - MPZ 0: 384 KiB of 26-bit Kronecker-packed words (16 random payload bits + 10 guard 0-bits)
    //  - MPZ 1: 1 MiB all-zero limbs (tests MODE_ALL_ZERO)
    //  - MPZ 2: 600 KiB incompressible pseudo-random limbs (tests MODE_RAW passthrough)
    //  - MPZ 3: 64 B small MPZ (tests <4 KiB inline raw inside adaptive stream)
    //  - MPZ 4: 128 KiB of 30-bit Kronecker-packed words with mutated d_ptr (tests exception + adaptive)
    let base_addr = 0x70_0000_0000u64;
    let mut b = Vec::new();
    b.extend_from_slice(b"olean");
    b.push(2);
    b.push(1); // GMP
    b.extend_from_slice(&[0u8; 33]);
    b.extend_from_slice(&[b'c'; 40]);
    b.extend_from_slice(&base_addr.to_le_bytes());
    let root_off = b.len();
    b.extend_from_slice(&0u64.to_le_bytes());

    let append_mpz = |buf: &mut Vec<u8>, limbs: &[u8], mutate_exc: bool| -> u64 {
        assert_eq!(limbs.len() % 8, 0);
        let obj_addr = base_addr + buf.len() as u64;
        let raw_len = 24 + limbs.len();
        let nlimbs = (limbs.len() / 8) as i32;
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(raw_len as u16).to_le_bytes());
        buf.push(0);
        buf.push(250); // TAG_MPZ
        buf.extend_from_slice(&nlimbs.to_le_bytes()); // alloc
        buf.extend_from_slice(&nlimbs.to_le_bytes()); // size
        let d_ptr = if mutate_exc {
            (obj_addr + 24) ^ 0x10
        } else {
            obj_addr + 24
        };
        buf.extend_from_slice(&d_ptr.to_le_bytes());
        buf.extend_from_slice(limbs);
        obj_addr
    };

    let pack_kronecker = |bytes_len: usize, width: usize, payload_bits: usize, seed: u64| -> Vec<u8> {
        let mut out = vec![0u8; bytes_len];
        let n_words = (bytes_len * 8) / width;
        let mask = (1u64 << payload_bits) - 1;
        let mut rng = seed;
        for i in 0..n_words {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let val = (rng >> (64 - payload_bits)) & mask;
            let bit_off = i * width;
            let byte_off = bit_off >> 3;
            let shift = bit_off & 7;
            let shifted = val << shift;
            let le = shifted.to_le_bytes();
            let n_lo = (out.len() - byte_off).min(8);
            for j in 0..n_lo {
                out[byte_off + j] |= le[j];
            }
            if shift != 0 && shift + width > 64 && byte_off + 8 < out.len() {
                out[byte_off + 8] |= (val >> (64 - shift)) as u8;
            }
        }
        out
    };

    let k26 = pack_kronecker(384 * 1024, 26, 16, 0x1111_2222_3333_4444);
    let zeros = vec![0u8; 1024 * 1024];
    let mut rng = 0xfeed_face_cafe_beefu64;
    let rand: Vec<u8> = (0..600 * 1024)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u8
        })
        .collect();
    let small = vec![0x5a; 64];
    let k30 = pack_kronecker(128 * 1024, 30, 18, 0x5555_6666_7777_8888);

    let a0 = append_mpz(&mut b, &k26, false);
    let a1 = append_mpz(&mut b, &zeros, false);
    let a2 = append_mpz(&mut b, &rand, false);
    let a3 = append_mpz(&mut b, &small, false);
    let a4 = append_mpz(&mut b, &k30, true);

    // Root array referencing all 5 MPZs
    let root = base_addr + b.len() as u64;
    let elems = [a0, a1, a2, a3, a4];
    b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 246]);
    b.extend_from_slice(&(elems.len() as u64).to_le_bytes());
    b.extend_from_slice(&(elems.len() as u64).to_le_bytes());
    for e in elems {
        b.extend_from_slice(&e.to_le_bytes());
    }
    b[root_off..root_off + 8].copy_from_slice(&root.to_le_bytes());

    let plain_z4 = zstd::bulk::compress(&b, 4).unwrap();
    for mode in [
        TransformMode::S13,
        TransformMode::S12,
        TransformMode::S11,
        TransformMode::S4,
    ] {
        let arch = compress_segments(
            &[SegmentInput {
                kind: SegmentKind::Olean,
                data: &b,
            }],
            &[],
            CompressOptions {
                mode,
                backend: Backend::Zstd,
                level: 4,
                threads: 4,
            },
        )
        .unwrap();
        let info = inspect(&arch).unwrap();
        assert_eq!(
            info.mode,
            match mode {
                TransformMode::S13 => ArchiveMode::S13,
                TransformMode::S12 => ArchiveMode::S12,
                TransformMode::S11 => ArchiveMode::S11,
                TransformMode::S4 => ArchiveMode::S4,
            }
        );
        assert!(info.mpz_adaptive, "expected adaptive MPZ codec to activate");
        assert!(info.has_exceptions, "expected exception flag for mutated MPZ d_ptr");
        assert!(
            arch.len() < plain_z4.len(),
            "expected adaptive MPZ archive ({}) to beat plain zstd:4 ({})",
            arch.len(),
            plain_z4.len()
        );
        let dec = decompress_segments(
            &arch,
            &[],
            DecompressOptions {
                threads: 4,
                ..DecompressOptions::default()
            },
        )
        .unwrap();
        assert_eq!(dec[0].data, b);

        // Verify streaming writer decode & streaming verify match bit-exact.
        let mut streamed = Vec::new();
        let segs = decompress_segments_to_writers(
            &arch,
            &[],
            DecompressOptions {
                threads: 4,
                ..DecompressOptions::default()
            },
            vec![&mut streamed],
        )
        .unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(streamed, b);
        verify_with_opts(
            &arch,
            &[],
            DecompressOptions {
                threads: 4,
                ..DecompressOptions::default()
            },
        )
        .unwrap();

        // Corrupt the final byte -> must return Err cleanly.
        let mut bad = arch.clone();
        let last_idx = bad.len() - 1;
        bad[last_idx] ^= 0xff;
        assert!(decompress_segments(&bad, &[], DecompressOptions::default()).is_err());
    }

    // Verify normal small-MPZ AST .olean stays non-adaptive (mpz_adaptive == false),
    // and --mode s11 stays OLNZ v1 S11 compatible.
    let (small_ast, _) = make_synthetic_olean(0x80_0000_0000, true);
    let mut padded_ast = small_ast;
    let sa_off = padded_ast.len();
    padded_ast.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 248]);
    padded_ast.extend_from_slice(&20_000u64.to_le_bytes());
    padded_ast.extend_from_slice(&20_000u64.to_le_bytes());
    padded_ast.resize(sa_off + 24 + 20_000, 0);
    let arch_ast = compress_segments(
        &[SegmentInput {
            kind: SegmentKind::Olean,
            data: &padded_ast,
        }],
        &[],
        CompressOptions {
            mode: TransformMode::S11,
            ..CompressOptions::default()
        },
    )
    .unwrap();
    let ast_info = inspect(&arch_ast).unwrap();
    assert_eq!(ast_info.mode, ArchiveMode::S11);
    assert!(!ast_info.mpz_adaptive, "normal AST .olean must stay OLNZ v1 compatible");
}

#[test]
fn s12_curried_spine_varint_split_beats_s11_and_parallel_is_deterministic() {
    // Construct a synthetic curried Expr.app DAG with 120 distinct polymorphic heads and
    // repeated (head, arg_pos) type/instance arguments plus >300 non-hot shared args
    // so S12's spine predictor, fixed 1B MRU, and varint-split all exercise heavily!
    let base_addr = 0x90_0000_0000u64;
    let mut b = Vec::new();
    b.extend_from_slice(b"olean");
    b.push(2);
    b.push(1);
    b.extend_from_slice(&[0u8; 33]);
    b.extend_from_slice(&[b'd'; 40]);
    b.extend_from_slice(&base_addr.to_le_bytes());
    let root_off = b.len();
    b.extend_from_slice(&0u64.to_le_bytes());

    let mut heads = Vec::new();
    let mut args = Vec::new();
    for k in 0..400u64 {
        let addr = base_addr + b.len() as u64;
        let s = format!("Ident_{k:04}");
        b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 249]);
        b.extend_from_slice(&((s.len() + 1) as u64).to_le_bytes());
        b.extend_from_slice(&((s.len() + 1) as u64).to_le_bytes());
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
        b.push(0);
        while b.len() & 7 != 0 {
            b.push(0);
        }
        if k < 120 {
            heads.push(addr);
        } else {
            args.push(addr);
        }
    }

    // Build 4,000 curried 3-argument applications: (((head_h arg_a) arg_b) arg_c)
    // with pseudo-random head selection (non-periodic, like real Lean proof terms!)
    // where arg_a, arg_b depend on head_h (like Lean type + typeclass instance!)
    let mut app_roots = Vec::new();
    let mut rng = 0x1234_5678_9abc_def0u64;
    for i in 0..4000usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let h = ((rng >> 32) as usize) % heads.len();
        let a0 = args[(h * 2) % args.len()];
        let a1 = args[(h * 2 + 1) % args.len()];
        let a2 = args[(h * 2 + (((rng >> 16) as usize) % 3)) % args.len()];

        let p1 = base_addr + b.len() as u64;
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&32u16.to_le_bytes());
        b.push(2);
        b.push(5);
        b.extend_from_slice(&heads[h].to_le_bytes());
        b.extend_from_slice(&a0.to_le_bytes());
        b.extend_from_slice(&(i as u64).to_le_bytes());

        let p2 = base_addr + b.len() as u64;
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&32u16.to_le_bytes());
        b.push(2);
        b.push(5);
        b.extend_from_slice(&p1.to_le_bytes());
        b.extend_from_slice(&a1.to_le_bytes());
        b.extend_from_slice(&((i as u64) ^ 0x55aa).to_le_bytes());

        let p3 = base_addr + b.len() as u64;
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&32u16.to_le_bytes());
        b.push(2);
        b.push(5);
        b.extend_from_slice(&p2.to_le_bytes());
        b.extend_from_slice(&a2.to_le_bytes());
        b.extend_from_slice(&((i as u64) ^ 0xaa55).to_le_bytes());
        app_roots.push(p3);
    }

    let root = base_addr + b.len() as u64;
    b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 246]);
    b.extend_from_slice(&(app_roots.len() as u64).to_le_bytes());
    b.extend_from_slice(&(app_roots.len() as u64).to_le_bytes());
    for r in &app_roots {
        b.extend_from_slice(&r.to_le_bytes());
    }
    b[root_off..root_off + 8].copy_from_slice(&root.to_le_bytes());

    let seg = [SegmentInput {
        kind: SegmentKind::Olean,
        data: &b,
    }];
    let arch_s11 = compress_segments(
        &seg,
        &[],
        CompressOptions {
            mode: TransformMode::S11,
            backend: Backend::Zstd,
            level: 4,
            threads: 1,
        },
    )
    .unwrap();
    let arch_s12_1t = compress_segments(
        &seg,
        &[],
        CompressOptions {
            mode: TransformMode::S12,
            backend: Backend::Zstd,
            level: 4,
            threads: 1,
        },
    )
    .unwrap();
    let arch_s12_4t = compress_segments(
        &seg,
        &[],
        CompressOptions {
            mode: TransformMode::S12,
            backend: Backend::Zstd,
            level: 4,
            threads: 4,
        },
    )
    .unwrap();

    let arch_s13_1t = compress_segments(
        &seg,
        &[],
        CompressOptions {
            mode: TransformMode::S13,
            backend: Backend::Zstd,
            level: 4,
            threads: 1,
        },
    )
    .unwrap();
    let arch_s13_4t = compress_segments(
        &seg,
        &[],
        CompressOptions {
            mode: TransformMode::S13,
            backend: Backend::Zstd,
            level: 4,
            threads: 4,
        },
    )
    .unwrap();

    assert_eq!(
        arch_s12_1t, arch_s12_4t,
        "parallel S12 must be byte-identical to 1t S12"
    );
    assert_eq!(
        arch_s13_1t, arch_s13_4t,
        "parallel S13 must be byte-identical to 1t S13"
    );
    assert!(
        arch_s12_1t.len() < arch_s11.len(),
        "expected S12 ({}) < S11 ({}) on curried Expr.app DAG",
        arch_s12_1t.len(),
        arch_s11.len()
    );
    assert!(
        arch_s13_1t.len() < arch_s12_1t.len(),
        "expected S13 ({}) < S12 ({}) on curried Expr.app DAG",
        arch_s13_1t.len(),
        arch_s12_1t.len()
    );
    let hdr = inspect_header(&arch_s12_1t, 64 * 1024 * 1024).unwrap();
    assert_eq!(hdr.mode, ArchiveMode::S12);
    let hdr13 = inspect_header(&arch_s13_1t, 64 * 1024 * 1024).unwrap();
    assert_eq!(hdr13.mode, ArchiveMode::S13);
    let dec = decompress_segments(
        &arch_s12_1t,
        &[],
        DecompressOptions {
            threads: 4,
            ..DecompressOptions::default()
        },
    )
    .unwrap();
    assert_eq!(dec[0].data, b);
    let dec13 = decompress_segments(
        &arch_s13_1t,
        &[],
        DecompressOptions {
            threads: 4,
            ..DecompressOptions::default()
        },
    )
    .unwrap();
    assert_eq!(dec13[0].data, b);
}

#[test]
fn s13_canonical_preorder_spine_and_dead_object_postorder_fallback() {
    // 1. Strictly canonical left-to-right DFS .olean with deep SPINE(20) chains (tests SPINE_LONG!),
    //    shared intermediate spines, nested apps, regular ctors, arrays, strings, scalar arrays, MPZs.
    let base = 0xa0_0000_0000u64;
    let mut b = Vec::new();
    b.extend_from_slice(b"olean");
    b.push(2);
    b.push(1);
    b.extend_from_slice(&[0u8; 33]);
    b.extend_from_slice(&[b'e'; 40]);
    b.extend_from_slice(&base.to_le_bytes());
    let root_off = b.len();
    b.extend_from_slice(&0u64.to_le_bytes());

    let push_str = |buf: &mut Vec<u8>, s: &str| -> u64 {
        let addr = base + buf.len() as u64;
        buf.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 249]);
        buf.extend_from_slice(&((s.len() + 1) as u64).to_le_bytes());
        buf.extend_from_slice(&((s.len() + 1) as u64).to_le_bytes());
        buf.extend_from_slice(&(s.chars().count() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        while buf.len() & 7 != 0 {
            buf.push(0);
        }
        addr
    };
    let push_app = |buf: &mut Vec<u8>, f: u64, a: u64, h: u64| -> u64 {
        let addr = base + buf.len() as u64;
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&32u16.to_le_bytes());
        buf.push(2);
        buf.push(5);
        buf.extend_from_slice(&f.to_le_bytes());
        buf.extend_from_slice(&a.to_le_bytes());
        buf.extend_from_slice(&h.to_le_bytes());
        addr
    };

    // Build canonical left-to-right DFS: root Array contains 200 items, each built in DFS order.
    let mut items = Vec::new();
    // First item introduces shared head and a 20-arg spine (exercises SPINE_LONG k=20!)
    let h0 = push_str(&mut b, "Mathlib.Group.mul_assoc");
    let mut cur = h0;
    for j in 0..20u64 {
        let arg = push_str(&mut b, &format!("arg_{j}"));
        cur = push_app(&mut b, cur, arg, j.wrapping_mul(0x9e37));
    }
    let shared_spine = cur;
    items.push(shared_spine);

    // Next 200 items reuse h0 and shared_spine (some inline sub-spines, some non-inline)
    for i in 1..=200u64 {
        let mut s = if i % 5 == 0 {
            // Inline nested spine head where intermediate app is shared
            let a0 = push_str(&mut b, &format!("h_{i}"));
            push_app(&mut b, a0, h0, i)
        } else {
            h0
        };
        for j in 0..4u64 {
            let arg = if j == 0 {
                h0
            } else if j == 1 {
                shared_spine
            } else if j == 2 {
                ((i + j) << 1) | 1
            } else {
                push_str(&mut b, &format!("leaf_{i}_{j}"))
            };
            s = push_app(&mut b, s, arg, (i << 8) | j);
        }
        items.push(s);
    }

    let root = base + b.len() as u64;
    b.extend_from_slice(&[0, 0, 0, 0, 1, 0, 0, 246]);
    b.extend_from_slice(&(items.len() as u64).to_le_bytes());
    b.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for it in &items {
        b.extend_from_slice(&it.to_le_bytes());
    }
    b[root_off..root_off + 8].copy_from_slice(&root.to_le_bytes());

    let arch = compress_segments(
        &[SegmentInput {
            kind: SegmentKind::Olean,
            data: &b,
        }],
        &[],
        CompressOptions {
            mode: TransformMode::S13,
            backend: Backend::Zstd,
            level: 4,
            threads: 2,
        },
    )
    .unwrap();
    let info = verify(&arch, &[], 64 * 1024 * 1024).unwrap();
    assert_eq!(info.mode, ArchiveMode::S13);
    let dec = decompress_segments(&arch, &[], DecompressOptions::default()).unwrap();
    assert_eq!(dec[0].data, b);

    // 2. Append an unreferenced dead object right after root -> forces Post-Order S13 fallback!
    let mut b_dead = b.clone();
    let _dead = push_str(&mut b_dead, "unreferenced_dead_object");
    let arch_dead = compress_segments(
        &[SegmentInput {
            kind: SegmentKind::Olean,
            data: &b_dead,
        }],
        &[],
        CompressOptions {
            mode: TransformMode::S13,
            backend: Backend::Zstd,
            level: 4,
            threads: 1,
        },
    )
    .unwrap();
    let info_dead = verify(&arch_dead, &[], 64 * 1024 * 1024).unwrap();
    assert_eq!(info_dead.mode, ArchiveMode::S13);
    let dec_dead = decompress_segments(&arch_dead, &[], DecompressOptions::default()).unwrap();
    assert_eq!(dec_dead[0].data, b_dead);
}

#[test]
fn pack_and_unpack_columnar_solid_archive_and_cli_filter() {
    // Library API test: multi-bucket pack with S13, selective filter, verify, and path-traversal guard.
    let (m0, _) = make_synthetic_olean(0x1_0000_0000, true);
    let (m1, _) = make_synthetic_olean(0x2_0000_0000, true);
    let (m2, _) = make_synthetic_olean(0x3_0000_0000, false);
    let raw_non_olean = b"not an olean fallback blob".to_vec();

    let inputs = vec![
        PackModuleInput {
            rel_path: "Mathlib/Algebra/A.olean".into(),
            segments: vec![
                SegmentInput {
                    kind: SegmentKind::Olean,
                    data: &m0,
                },
                SegmentInput {
                    kind: SegmentKind::Private,
                    data: &m1,
                },
            ],
        },
        PackModuleInput {
            rel_path: "Mathlib/Algebra/B.olean".into(),
            segments: vec![SegmentInput {
                kind: SegmentKind::Olean,
                data: &m2,
            }],
        },
        PackModuleInput {
            rel_path: "Mathlib/Order/C.olean".into(),
            segments: vec![SegmentInput {
                kind: SegmentKind::Olean,
                data: &raw_non_olean,
            }],
        },
    ];

    let mut pack_bytes = Vec::new();
    let idx = pack_modules_to_writer(
        &inputs,
        PackOptions {
            mode: TransformMode::S13,
            backend: Backend::Zstd,
            level: 9,
            bucket_size: 2, // force 2 buckets
            threads: 2,
        },
        &mut pack_bytes,
    )
    .unwrap();
    assert_eq!(idx.buckets.len(), 2);
    assert_eq!(idx.total_modules, 3);
    assert_eq!(idx.total_files, 4);

    let inspected = inspect_pack(&pack_bytes).unwrap();
    assert_eq!(inspected.total_modules, 3);
    assert_eq!(inspected.buckets.len(), 2);
    verify_pack(&pack_bytes, 2).unwrap();

    // Selective unpack: only Mathlib/Order/ (touches only bucket 1)
    let (_, filtered) = unpack_modules(
        &pack_bytes,
        Some("Mathlib/Order/"),
        true,
        64 * 1024 * 1024,
        2,
    )
    .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].rel_path, "Mathlib/Order/C.olean");
    assert_eq!(filtered[0].segments[0].1, raw_non_olean);

    // Path traversal must be rejected on pack
    let bad_input = vec![PackModuleInput {
        rel_path: "../escape.olean".into(),
        segments: vec![SegmentInput {
            kind: SegmentKind::Olean,
            data: &m0,
        }],
    }];
    let mut bad_buf = Vec::new();
    assert!(pack_modules_to_writer(&bad_input, PackOptions::default(), &mut bad_buf).is_err());

    // End-to-end CLI pack / info / verify / unpack --filter
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_oleanz"));
    let tmp = std::env::temp_dir().join(format!("oleanz_pack_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let src = tmp.join("src");
    fs::create_dir_all(src.join("PkgA")).unwrap();
    fs::create_dir_all(src.join("PkgB")).unwrap();
    fs::write(src.join("PkgA/One.olean"), &m0).unwrap();
    fs::write(src.join("PkgA/One.olean.private"), &m1).unwrap();
    fs::write(src.join("PkgB/Two.olean"), &m2).unwrap();

    let pack_file = tmp.join("repo.olnzpack");
    assert!(Command::new(&bin)
        .args([
            "pack",
            src.to_str().unwrap(),
            "-o",
            pack_file.to_str().unwrap(),
            "--bucket-size",
            "1",
        ])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(&bin)
        .args(["info", pack_file.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(&bin)
        .args(["verify", pack_file.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    // --max-size applies to the whole pack, including companions across buckets.
    let expanded = m0.len() + m1.len() + m2.len();
    let verify_limited = |limit: usize| {
        Command::new(&bin)
            .arg("verify")
            .arg(&pack_file)
            .arg("--max-size")
            .arg(limit.to_string())
            .args(["-j", "1"])
            .output()
            .unwrap()
    };
    assert!(verify_limited(expanded).status.success());
    let over_limit = verify_limited(expanded - 1);
    assert!(!over_limit.status.success());
    let expected = format!("expanded size {expanded} exceeds limit {}", expanded - 1);
    assert!(String::from_utf8_lossy(&over_limit.stderr).contains(&expected));

    let out_all = tmp.join("out_all");
    assert!(Command::new(&bin)
        .args([
            "unpack",
            pack_file.to_str().unwrap(),
            "-o",
            out_all.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read(out_all.join("PkgA/One.olean")).unwrap(), m0);
    assert_eq!(
        fs::read(out_all.join("PkgA/One.olean.private")).unwrap(),
        m1
    );
    assert_eq!(fs::read(out_all.join("PkgB/Two.olean")).unwrap(), m2);

    let out_sub = tmp.join("out_sub");
    assert!(Command::new(&bin)
        .args([
            "unpack",
            pack_file.to_str().unwrap(),
            "-o",
            out_sub.to_str().unwrap(),
            "--filter",
            "PkgB/",
        ])
        .status()
        .unwrap()
        .success());
    assert!(!out_sub.join("PkgA/One.olean").exists());
    assert_eq!(fs::read(out_sub.join("PkgB/Two.olean")).unwrap(), m2);

    let _ = fs::remove_dir_all(&tmp);
}

#[cfg(feature = "xz")]
#[test]
fn roundtrip_xz_backend() {
    let (raw, _) = make_synthetic_olean(0x5_0000_0000, true);
    for mode in [TransformMode::S13, TransformMode::S12, TransformMode::S11] {
        let arch = compress_segments(
            &[SegmentInput {
                kind: SegmentKind::Olean,
                data: &raw,
            }],
            &[],
            CompressOptions {
                mode,
                backend: Backend::Xz,
                level: 6,
                threads: 1,
            },
        )
        .unwrap();
        let dec = decompress_segments(&arch, &[], DecompressOptions::default()).unwrap();
        assert_eq!(dec[0].data, raw);
    }
}
