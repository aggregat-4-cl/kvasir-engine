#!/usr/bin/env python3
"""Generate /tmp/kvasir_test.gguf (Qwen2-style tiny model, Q8_0 + F32
tensors, byte-level BPE with real merges and ChatML specials) and
/tmp/jarvis_card.json for end-to-end validation of kvasir-engine."""
import json
import math
import os
import random
import struct
import sys

OUT_GGUF = sys.argv[1] if len(sys.argv) > 1 else "/tmp/kvasir_test.gguf"
OUT_CARD = sys.argv[2] if len(sys.argv) > 2 else "/tmp/jarvis_card.json"

H = 32
I = 64
L = 2
NH = 4
NKV = 2
HD = 8
KV = NKV * HD
CTX = 1024
ROPE = 10000.0
EPS = 1e-5


def byte_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, cs))


B2U = byte_to_unicode()
byte_tokens = [chr(B2U[b]) for b in range(256)]
specials = [
    "<|im_start|>",
    "<|im_end|>",
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|endoftext|>",
    "<s>",
]
merged = ["Ho", "Hol", "Hola", "\u0120K", "\u0120Ka", "\u0120Kas", "\u0120Kasi", "\u0120Kasir"]
merges = ["H o", "Ho l", "Hol a", "\u0120 K", "\u0120K a", "\u0120Ka s", "\u0120Kas i", "\u0120Kasi r"]
tokens = byte_tokens + specials + merged
V = len(tokens)
SPECIAL_END = 256 + len(specials)
assert V == 272
assert tokens.index("<|im_start|>") == 256
EOS_ID = tokens.index("<|im_end|>")
BOS_ID = tokens.index("<|begin_of_text|>")
UNK_ID = tokens.index("<|endoftext|>")

random.seed(0x484F4C4C45)
TENSORS = []  # (name, dims, ggml_type, raw_bytes)


def gstr(s):
    if isinstance(s, str):
        s = s.encode("utf-8")
    return struct.pack("<Q", len(s)) + s


def kv_u32(key, val):
    return gstr(key) + struct.pack("<II", 4, val)


def kv_i32(key, val):
    return gstr(key) + struct.pack("<Ii", 5, val)


def kv_f32(key, val):
    return gstr(key) + struct.pack("<If", 6, val)


def kv_bool(key, val):
    return gstr(key) + struct.pack("<I?", 7, bool(val))


def kv_str(key, val):
    return gstr(key) + struct.pack("<I", 8) + gstr(val)


def kv_array_str(key, arr):
    out = gstr(key) + struct.pack("<IIQ", 9, 8, len(arr))
    for s in arr:
        out += gstr(s)
    return out


def kv_array_f32(key, arr):
    out = gstr(key) + struct.pack("<IIQ", 9, 6, len(arr))
    return out + struct.pack("<%df" % len(arr), *arr)


def kv_array_i32(key, arr):
    out = gstr(key) + struct.pack("<IIQ", 9, 5, len(arr))
    return out + struct.pack("<%di" % len(arr), *arr)


def all_ones(n):
    return [1.0] * n


def rand_vec(n, scale=0.08):
    return [random.uniform(-scale, scale) for _ in range(n)]


def f32_bytes(vals):
    return struct.pack("<%df" % len(vals), *vals)


def q8_0_bytes(vals):
    assert len(vals) % 32 == 0
    out = bytearray()
    for off in range(0, len(vals), 32):
        block = vals[off:off + 32]
        amax = max(abs(x) for x in block)
        d = amax / 127.0 if amax > 0 else 0.0
        out += struct.pack("<e", d)
        if d == 0:
            out += bytes(32)
        else:
            q = []
            for x in block:
                qi = int(round(x / d))
                if qi > 127:
                    qi = 127
                if qi < -127:
                    qi = -127
                q.append(qi)
            out += struct.pack("<32b", *q)
    return bytes(out)


def add_tensor(name, dims, ggml_type, vals):
    if ggml_type == 0:
        raw = f32_bytes(vals)
    elif ggml_type == 8:
        raw = q8_0_bytes(vals)
    else:
        raise ValueError(ggml_type)
    TENSORS.append((name, dims, ggml_type, raw))


# Global tensors
embed = [random.uniform(-0.12, 0.12) for _ in range(V * H)]
add_tensor("token_embd.weight", [H, V], 0, embed)  # F32
add_tensor("output_norm.weight", [H], 0, all_ones(H))  # F32

out_w = rand_vec(V * H, 0.09)
# Quiet the control-token rows so synthetic generation does not stop on EOS.
for sid in list(range(256, SPECIAL_END)):
    for j in range(H):
        out_w[sid * H + j] = 0.0
add_tensor("output.weight", [H, V], 8, out_w)  # Q8_0

for l in range(L):
    add_tensor(f"blk.{l}.attn_norm.weight", [H], 0, all_ones(H))
    add_tensor(f"blk.{l}.ffn_norm.weight", [H], 0, all_ones(H))
    add_tensor(f"blk.{l}.attn_q.weight", [H, H], 8, rand_vec(H * H, 0.11))
    add_tensor(f"blk.{l}.attn_q.bias", [H], 0, rand_vec(H, 0.01))
    add_tensor(f"blk.{l}.attn_k.weight", [H, KV], 8, rand_vec(KV * H, 0.11))
    add_tensor(f"blk.{l}.attn_k.bias", [KV], 0, rand_vec(KV, 0.01))
    add_tensor(f"blk.{l}.attn_v.weight", [H, KV], 8, rand_vec(KV * H, 0.11))
    add_tensor(f"blk.{l}.attn_v.bias", [KV], 0, rand_vec(KV, 0.01))
    # One F32 projection matrix to exercise F32 alongside Q8_0.
    add_tensor(f"blk.{l}.attn_output.weight", [H, H], 0, rand_vec(H * H, 0.09))
    add_tensor(f"blk.{l}.ffn_gate.weight", [H, I], 8, rand_vec(I * H, 0.10))
    add_tensor(f"blk.{l}.ffn_up.weight", [H, I], 8, rand_vec(I * H, 0.10))
    add_tensor(f"blk.{l}.ffn_down.weight", [I, H], 8, rand_vec(H * I, 0.09))

# Metadata
kvs = [
    kv_str("general.architecture", "qwen2"),
    kv_str("general.name", "Kvasir Synthetic Test"),
    kv_u32("general.alignment", 32),
    kv_u32("qwen2.block_count", L),
    kv_u32("qwen2.embedding_length", H),
    kv_u32("qwen2.feed_forward_length", I),
    kv_u32("qwen2.attention.head_count", NH),
    kv_u32("qwen2.attention.head_count_kv", NKV),
    kv_u32("qwen2.context_length", CTX),
    kv_f32("qwen2.rope.freq_base", ROPE),
    kv_f32("qwen2.attention.layer_norm_rms_epsilon", EPS),
    kv_str("tokenizer.ggml.model", "gpt2"),
    kv_array_str("tokenizer.ggml.tokens", tokens),
    kv_array_f32("tokenizer.ggml.scores", [0.0] * V),
    kv_array_i32("tokenizer.ggml.token_type", [3 if 256 <= i < SPECIAL_END else 1 for i in range(V)]),
    kv_array_str("tokenizer.ggml.merges", merges),
    kv_u32("tokenizer.ggml.bos_token_id", BOS_ID),
    kv_u32("tokenizer.ggml.eos_token_id", EOS_ID),
    kv_u32("tokenizer.ggml.unknown_token_id", UNK_ID),
    kv_bool("tokenizer.ggml.add_bos_token", False),
    kv_str("tokenizer.chat_template",
           "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
           "{{ message['content'] }}<|im_end|>\n{% endfor %}"
           "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"),
]

header = struct.pack("<IIQQ", 0x46554747, 3, len(TENSORS), len(kvs))
meta = b"".join(kvs)
tensor_info = bytearray()
payload = bytearray()
for name, dims, ggml_type, raw in TENSORS:
    while len(payload) % 32 != 0:
        payload += b"\x00"
    off = len(payload)
    payload += raw
    tensor_info += gstr(name)
    tensor_info += struct.pack("<I", len(dims))
    for d in dims:
        tensor_info += struct.pack("<Q", d)
    tensor_info += struct.pack("<IQ", ggml_type, off)

pad = (32 - ((len(header) + len(meta) + len(tensor_info)) % 32)) % 32
with open(OUT_GGUF, "wb") as f:
    f.write(header)
    f.write(meta)
    f.write(tensor_info)
    f.write(b"\x00" * pad)
    f.write(payload)

card = {
    "name": "Jarvis",
    "system_prompt": "Eres Jarvis, el asistente local de Kvasir Engine. Responde con claridad y precisión.",
    "personality": "Formal, cercano, técnico y breve.",
    "rules": [
        "Responde en el idioma del usuario.",
        "No inventes datos que no estén en el contexto.",
        "Usa español por defecto."
    ],
    "examples": [
        {"user": "Hola", "assistant": "Hola. ¿En qué puedo ayudarte?"},
        {"user": "¿Qué eres?", "assistant": "Soy Jarvis, ejecutado por Kvasir Engine."}
    ],
    "stop_sequences": ["###", "<|im_end|>"]
}
with open(OUT_CARD, "w", encoding="utf-8") as f:
    json.dump(card, f, ensure_ascii=False, indent=2)
    f.write("\n")

print(f"wrote {OUT_GGUF}: {os.path.getsize(OUT_GGUF)} bytes, V={V}, H={H}, I={I}, L={L}, tensors={len(TENSORS)}")
print(f"wrote {OUT_CARD}: {os.path.getsize(OUT_CARD)} bytes")
