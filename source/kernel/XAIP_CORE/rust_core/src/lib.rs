//! Bounded std-only kernels. Callers own valid, non-overlapping allocations.
//! Length/null checks reject malformed descriptors before constructing slices.
use std::{collections::{BTreeSet, HashMap}, slice, sync::{Mutex, OnceLock}};
const MAX_ROWS: usize = 4096;
const MAX_CELLS: usize = 1_048_576;
const MAX_SCAN_BYTES: usize = 16 * 1_048_576;
const MAX_SCAN_TOKENS: usize = 1_048_576;

const SHA256_K: [u32; 64] = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = [0x6a09e667u32,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                     0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
    let blocks = (data.len() + 9 + 63) / 64;
    let bit_length = (data.len() as u64 * 8).to_be_bytes();
    for block in 0..blocks {
        let mut bytes = [0u8; 64];
        for (i, byte) in bytes.iter_mut().enumerate() {
            let at = block * 64 + i;
            *byte = if at < data.len() { data[at] }
                else if at == data.len() { 0x80 }
                else if at >= blocks * 64 - 8 { bit_length[at - (blocks * 64 - 8)] }
                else { 0 };
        }
        let mut words = [0u32; 64];
        for i in 0..16 { words[i] = u32::from_be_bytes(bytes[i*4..i*4+4].try_into().unwrap()); }
        for i in 16..64 {
            let a = words[i-15]; let b = words[i-2];
            let s0 = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
            let s1 = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
            words[i] = words[i-16].wrapping_add(s0).wrapping_add(words[i-7]).wrapping_add(s1);
        }
        let [mut a,mut b,mut c,mut d,mut e,mut f,mut g,mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(words[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h=g; g=f; f=e; e=d.wrapping_add(t1); d=c; c=b; b=a; a=t1.wrapping_add(t2);
        }
        for (slot, value) in state.iter_mut().zip([a,b,c,d,e,f,g,h]) { *slot = slot.wrapping_add(value); }
    }
    let mut output = [0u8; 32];
    for (i, value) in state.iter().enumerate() { output[i*4..i*4+4].copy_from_slice(&value.to_be_bytes()); }
    output
}

fn scan_token_hash(token: &str) -> u64 {
    // FNV-1a is deliberately small and specified byte-for-byte in the Python
    // fallback as well. It is a token fingerprint, not a cryptographic MAC.
    let mut hash = 0xcbf29ce484222325u64;
    for byte in token.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn scan_identifier_source(source: &[u8]) -> Option<(Vec<u64>, usize, usize)> {
    if source.len() > MAX_SCAN_BYTES { return None; }
    let text = std::str::from_utf8(source).ok()?;
    let line_count = if source.is_empty() { 0 } else {
        source.iter().filter(|&&byte| byte == b'\n').count()
            - usize::from(source.last() == Some(&b'\n')) + 1
    };
    let mut import_count = 0usize;
    for line in text.split('\n') {
        let trimmed = line.trim_start_matches(|ch: char| ch == ' ' || ch == '\t' || ch == '\r');
        if trimmed == "import" || trimmed.starts_with("import ") || trimmed.starts_with("import\t")
            || trimmed == "from" || trimmed.starts_with("from ") || trimmed.starts_with("from\t")
            || trimmed == "use" || trimmed.starts_with("use ") || trimmed.starts_with("use\t") {
            import_count = import_count.saturating_add(1);
        }
    }
    let mut hashes = Vec::new();
    let mut token_start = None;
    for (offset, ch) in text.char_indices().chain(std::iter::once((text.len(), '\0'))) {
        let identifier = ch == '_' || ch.is_alphabetic() || (token_start.is_some() && ch.is_numeric());
        if identifier {
            if token_start.is_none() { token_start = Some(offset); }
        } else if let Some(start) = token_start.take() {
            let token = &text[start..offset];
            if hashes.len() >= MAX_SCAN_TOKENS { return None; }
            hashes.push(scan_token_hash(token));
        }
    }
    Some((hashes, line_count, import_count))
}

/// Scan UTF-8 source bytes into ordered FNV-1a identifier hashes.
///
/// `hashes_len` is output capacity. `token_count`, `line_count`, and
/// `import_count` are required non-null output pointers. A return value of -2
/// reports an output buffer that is too small and leaves no partial hashes.
#[no_mangle]
pub unsafe extern "C" fn px_scan_identifier_tokens_u64(
    source: *const u8, source_len: usize, hashes: *mut u64, hashes_len: usize,
    token_count: *mut usize, line_count: *mut usize, import_count: *mut usize,
) -> i32 {
    if source_len > MAX_SCAN_BYTES || hashes_len > MAX_SCAN_TOKENS
        || !pointer_ok(source, source_len) || !pointer_ok(hashes, hashes_len)
        || !pointer_ok(token_count, 1) || !pointer_ok(line_count, 1) || !pointer_ok(import_count, 1) {
        return -1;
    }
    let bytes = read(source, source_len);
    let Some((values, lines, imports)) = scan_identifier_source(bytes) else { return -1; };
    *token_count = values.len(); *line_count = lines; *import_count = imports;
    if hashes_len < values.len() { return -2; }
    for (index, value) in values.iter().enumerate() { *hashes.add(index) = *value; }
    0
}

/// A row contains sorted UTF-8 names, each prefixed by a little-endian u16 byte
/// length, and one current f64 per name. Pointers remain owned by the caller.
#[repr(C)]
pub struct PxFeatureRow {
    pub tokens: *const u8,
    pub tokens_len: usize,
    pub values: *const f64,
    pub features: usize,
}

type Layout = Vec<(usize, f64)>;
struct TokenCache { layouts: HashMap<Vec<u8>, Layout>, bytes: usize }
static TOKEN_CACHE: OnceLock<Mutex<TokenCache>> = OnceLock::new();

fn token_layout(tokens: &[u8], features: usize) -> Option<Layout> {
    let mut at = 0; let mut previous: &[u8] = &[]; let mut result = Vec::with_capacity(features);
    for _ in 0..features {
        if at + 2 > tokens.len() { return None; }
        let size = u16::from_le_bytes([tokens[at], tokens[at+1]]) as usize; at += 2;
        if size == 0 || size > 1024 || size > tokens.len() - at { return None; }
        let name = &tokens[at..at+size]; at += size;
        let text = std::str::from_utf8(name).ok()?;
        if text.chars().count() > 256 || (!previous.is_empty() && previous >= name) { return None; }
        previous = name;
        let mut input = Vec::with_capacity(19 + size);
        input.extend_from_slice(b"projectx-feature-v1\0"); input.extend_from_slice(name);
        let digest = sha256(&input);
        let index = u32::from_be_bytes(digest[..4].try_into().unwrap()) as usize % 512;
        result.push((index, if digest[4] & 1 != 0 { 1.0 } else { -1.0 }));
    }
    if at != tokens.len() { return None; }
    Some(result)
}

#[no_mangle]
pub unsafe extern "C" fn px_hash_and_score_candidates_f64(rows: *const PxFeatureRow, rows_len: usize,
    weights: *const f64, weights_len: usize, bias: f64, output: *mut f64, output_len: usize) -> i32 {
    if rows_len > MAX_ROWS || weights_len != 512 || output_len != rows_len
        || !pointer_ok(rows, rows_len) || !pointer_ok(weights, weights_len) || !pointer_ok(output, output_len)
        || !bias.is_finite() || bias.abs() > 1e6 { return -1; }
    let w = read(weights, weights_len);
    if w.iter().any(|v| !v.is_finite() || v.abs() > 1e6) { return -1; }
    let rows = read(rows, rows_len); let mut total_bytes = 0usize;
    // Validate every numeric descriptor before scoring any candidate.
    for row in rows {
        if row.features > 512 || row.tokens_len > 512*1026
            || !pointer_ok(row.tokens, row.tokens_len) || !pointer_ok(row.values, row.features) { return -1; }
        total_bytes += row.tokens_len;
        if total_bytes > 8*1_048_576 || read(row.values, row.features).iter().any(|v| !v.is_finite() || v.abs() > 1e6) { return -1; }
    }
    let cache = TOKEN_CACHE.get_or_init(|| Mutex::new(TokenCache { layouts: HashMap::new(), bytes: 0 }));
    let Ok(mut cache) = cache.lock() else { return -1; };
    let mut scores = Vec::with_capacity(rows_len);
    for row in rows {
        let tokens = read(row.tokens, row.tokens_len);
        if !cache.layouts.contains_key(tokens) {
            let Some(layout) = token_layout(tokens, row.features) else { return -1; };
            if cache.layouts.len() >= 512 || cache.bytes + tokens.len() > 2*1_048_576 {
                cache.layouts.clear(); cache.bytes = 0;
            }
            cache.bytes += tokens.len(); cache.layouts.insert(tokens.to_vec(), layout);
        }
        let layout = &cache.layouts[tokens];
        // Cached bytes are exact verified tokens, never a trusted caller handle.
        if layout.len() != row.features { return -1; }
        let values = read(row.values, row.features);
        let mut projected = [0.0f64; 512]; let mut seen = [false; 512];
        let mut order = [0usize; 512]; let mut count = 0;
        for (&(index, sign), &value) in layout.iter().zip(values) {
            if value == 0.0 { continue; }
            if !seen[index] { seen[index] = true; order[count] = index; count += 1; }
            projected[index] += sign * value;
        }
        let mut squared = 0.0;
        for &index in &order[..count] { squared += projected[index] * projected[index]; }
        let norm = squared.sqrt(); let mut score = 0.0;
        if norm != 0.0 {
            for index in 0..512 {
                if projected[index] != 0.0 { score += w[index] * (projected[index] / norm); }
            }
        }
        scores.push(bias + score);
    }
    // An invalid later row cannot leave earlier output scores partially written.
    for (i, score) in scores.iter().enumerate() { *output.add(i) = *score; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn px_simulate_workspace_plan_hash(data: *const u8, data_len: usize,
    output: *mut u8, output_len: usize) -> i32 {
    if data_len == 0 || data_len > 4*1_048_576 || output_len != 32
        || !pointer_ok(data, data_len) || !pointer_ok(output, output_len) { return -1; }
    let data = read(data, data_len);
    // JSON safety and canonical serialization belong to the approved Python
    // facade; the ABI hashes those exact UTF-8 bytes without parsing/reformatting.
    if std::str::from_utf8(data).is_err() { return -1; }
    let digest = sha256(data);
    for (i, byte) in digest.iter().enumerate() { *output.add(i) = *byte; }
    0
}

fn pointer_ok<T>(p: *const T, n: usize) -> bool {
    n == 0 || (!p.is_null() && (p as usize) % std::mem::align_of::<T>() == 0)
}
unsafe fn read<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 { &[] } else { slice::from_raw_parts(p, n) }
}
unsafe fn sparse_ok(offsets: *const usize, offsets_len: usize, indices: *const u32,
                    values: *const f64, nnz: usize, rows: usize) -> bool {
    if rows > MAX_ROWS || nnz > MAX_ROWS * 512 || offsets_len != rows + 1
        || !pointer_ok(offsets, offsets_len) || !pointer_ok(indices, nnz)
        || !pointer_ok(values, nnz) { return false; }
    let o = read(offsets, offsets_len);
    if o[0] != 0 || o[rows] != nnz || o.windows(2).any(|x| x[0] > x[1] || x[1]-x[0] > 512) { return false; }
    !read(indices, nnz).iter().any(|&x| x >= 512) && read(values, nnz).iter().all(|x| x.is_finite() && x.abs() <= 1e6)
}

#[no_mangle]
pub unsafe extern "C" fn px_rank_linear_batch(offsets: *const usize, offsets_len: usize,
    indices: *const u32, values: *const f64, nnz: usize, rows: usize,
    weights: *const f64, weights_len: usize, bias: f64, output: *mut f64, output_len: usize) -> i32 {
    if weights_len != 512 || output_len != rows || !pointer_ok(weights, weights_len)
        || !pointer_ok(output, output_len) || !bias.is_finite() || bias.abs() > 1e6
        || !sparse_ok(offsets, offsets_len, indices, values, nnz, rows) { return -1; }
    let w = read(weights, weights_len);
    if w.iter().any(|x| !x.is_finite() || x.abs() > 1e6) { return -1; }
    let o=read(offsets, offsets_len); let ix=read(indices, nnz); let v=read(values, nnz);
    for r in 0..rows { let mut sum=0.0; for k in o[r]..o[r+1] { sum += w[ix[k] as usize] * v[k]; }
        *output.add(r) = bias + sum; }
    0
}

#[no_mangle]
pub unsafe extern "C" fn px_rank_mlp_batch(offsets: *const usize, offsets_len: usize,
    indices: *const u32, values: *const f64, nnz: usize, rows: usize,
    input_weights: *const f64, input_len: usize, hidden_bias: *const f64, hidden_len: usize,
    output_weights: *const f64, weights_len: usize, bias: f64, output: *mut f64, output_len: usize) -> i32 {
    if input_len != 512*32 || hidden_len != 32 || weights_len != 32 || output_len != rows
        || !pointer_ok(input_weights, input_len) || !pointer_ok(hidden_bias, hidden_len)
        || !pointer_ok(output_weights, weights_len) || !pointer_ok(output, output_len)
        || !bias.is_finite() || bias.abs() > 1e6
        || !sparse_ok(offsets, offsets_len, indices, values, nnz, rows) { return -1; }
    let iw=read(input_weights,input_len); let hb=read(hidden_bias,hidden_len); let ow=read(output_weights,weights_len);
    if iw.iter().chain(hb).chain(ow).any(|x| !x.is_finite() || x.abs() > 1e6) { return -1; }
    let o=read(offsets,offsets_len); let ix=read(indices,nnz); let v=read(values,nnz);
    for r in 0..rows { let mut total=0.0;
        for h in 0..32 { let mut sum=0.0; for k in o[r]..o[r+1] { sum += iw[h*512+ix[k] as usize]*v[k]; }
            total += ow[h]*(hb[h]+sum).max(0.0); }
        *output.add(r)=bias+total;
    } 0
}

// Opcodes: 0 literal, 1 x, 2 checked +, 3 checked -, 4 checked *.
#[no_mangle]
pub unsafe extern "C" fn px_eval_poly_int64_batch(offsets: *const usize, offsets_len: usize,
    ops: *const u8, literals: *const i64, ops_len: usize, candidates: usize,
    inputs: *const i64, inputs_len: usize, output: *mut i64, valid: *mut u8, output_len: usize) -> i32 {
    if candidates > 256 || inputs_len > MAX_ROWS || ops_len > 65536 || offsets_len != candidates+1
        || output_len != candidates.saturating_mul(inputs_len) || output_len > MAX_CELLS
        || !pointer_ok(offsets,offsets_len) || !pointer_ok(ops,ops_len) || !pointer_ok(literals,ops_len)
        || !pointer_ok(inputs,inputs_len) || !pointer_ok(output,output_len) || !pointer_ok(valid,output_len) { return -1; }
    let o=read(offsets,offsets_len); let op=read(ops,ops_len); let lit=read(literals,ops_len); let xs=read(inputs,inputs_len);
    if o[0]!=0 || o[candidates]!=ops_len || o.windows(2).any(|v| v[0]>=v[1] || v[1]>ops_len || v[1]-v[0]>256) { return -1; }
    for c in 0..candidates { let mut depth=0;
        for &instruction in &op[o[c]..o[c+1]] { match instruction { 0|1=>depth+=1, 2..=4=> { if depth<2{return -1;} depth-=1; }, _=>return -1 }
            if depth>256{return -1;} }
        if depth!=1{return -1;}
    }
    for c in 0..candidates { for (i,&x) in xs.iter().enumerate() { let mut stack=[0i64;256]; let mut depth=0; let mut ok=true;
        for k in o[c]..o[c+1] { if op[k]<=1 { stack[depth]=if op[k]==0{lit[k]}else{x}; depth+=1; }
            else { let b=stack[depth-1]; let a=stack[depth-2]; depth-=1;
                let value=match op[k] {2=>a.checked_add(b),3=>a.checked_sub(b),_=>a.checked_mul(b)};
                if let Some(v)=value {stack[depth-1]=v;} else {ok=false;break;} }
        }
        let at=c*inputs_len+i; *valid.add(at)=u8::from(ok); *output.add(at)=if ok{stack[0]}else{0};
    }} 0
}

fn distance(a: &[u32], b: &[u32]) -> u32 {
    if a.len().abs_diff(b.len())>2{return 3;}
    let mut previous=vec![3usize;b.len()+1]; for j in 0..=b.len().min(2){previous[j]=j;}
    for i in 1..=a.len() { let mut current=vec![3usize;b.len()+1]; if i<=2{current[0]=i;}
        let first=1usize.max(i.saturating_sub(2)); let last=b.len().min(i+2);
        for j in first..=last { current[j]=(previous[j]+1).min(current[j-1]+1).min(previous[j-1]+usize::from(a[i-1]!=b[j-1])).min(3); }
        previous=current;
    } previous[b.len()].min(3) as u32
}
#[no_mangle]
pub unsafe extern "C" fn px_token_jaccard_and_edit_distance(left_tokens: *const u8,left_tokens_len: usize,
    right_tokens: *const u8,right_tokens_len: usize,left: *const u32,left_len: usize,
    right: *const u32,right_len: usize,jaccard: *mut f64,edit_distance: *mut u32) -> i32 {
    if left_tokens_len>65536 || right_tokens_len>65536 || left_len>4096 || right_len>4096
        || !pointer_ok(left_tokens,left_tokens_len) || !pointer_ok(right_tokens,right_tokens_len)
        || !pointer_ok(left,left_len) || !pointer_ok(right,right_len) || !pointer_ok(jaccard,1) || !pointer_ok(edit_distance,1) {return -1;}
    let a: BTreeSet<&[u8]>=read(left_tokens,left_tokens_len).split(|&x|x==0).filter(|x|!x.is_empty()).collect();
    let b: BTreeSet<&[u8]>=read(right_tokens,right_tokens_len).split(|&x|x==0).filter(|x|!x.is_empty()).collect();
    let union=a.union(&b).count(); *jaccard=if union==0{1.0}else{a.intersection(&b).count() as f64/union as f64};
    *edit_distance=distance(read(left,left_len),read(right,right_len)); 0
}

#[no_mangle]
pub extern "C" fn px_rust_version() -> *const std::ffi::c_char { b"1.99.1\0".as_ptr().cast() }
