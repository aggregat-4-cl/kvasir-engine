# KVASIR Rattle Runtime — módulos certificados por Hipatia

Copyright (c) 2026 Aggregat 4 (Chile). SPDX-License-Identifier: Apache-2.0.

Esta carpeta contiene los cuatro módulos Rattle que **hipatia 1.0.0** compila
de forma real con `--emit-proof` y cuyos objetos nativos se enlazan dentro de
`dist/kvasir-engine`. No son un scaffold: cada función se traduce a código
x86-64 ELF y recibe un certificado `.proof` con estado
`VERIFIED (fail-closed)`.

| Módulo | Funciones certificadas | Integración en el runtime C |
|---|---|---|
| `src/gguf_loader.rt` | `rt_gguf_block_elems`, `rt_gguf_block_bytes`, `rt_gguf_tensor_bytes`, `rt_gguf_extent_fits`, `rt_gguf_header_ok`, `rt_gguf_aligned` | `src/gguf.c`: tamaño de bloques GGML, producto bloques→bytes, cabecera mágica/versión/límites, alineación de datos y guarda de extensión antes de decuantizar |
| `src/tokenizer.rt` | `rt_token_id_valid`, `rt_token_bpe_better`, `rt_token_special_better`, `rt_token_ctx_keep`, `rt_token_ctx_drop`, `rt_token_vocab_ok` | `src/tokenizer.c` y `src/inference.c`: ids de vocabulario, orden greedy de merges BPE, coincidencia más larga de tokens especiales y recorte de contexto |
| `src/card_loader.rt` | `rt_card_template_kind`, `rt_card_count_ok`, `rt_card_depth_ok`, `rt_card_depth_within`, `rt_card_system_within` | `src/card.c` y `src/inference.c`: plantilla ChatML/Llama-3, profundidad JSON y presupuestos de arreglos/reglas/stops |
| `src/inference.rt` | `rt_inference_choose_threads`, `rt_inference_logits_need`, `rt_inference_ctx_drop`, `rt_inference_preset_normalize`, `rt_inference_rydberg_enabled`, `rt_inference_is_stop`, `rt_inference_budget_ok`, `rt_kv_pos_valid`, `rt_kv_slice_fits` | `src/inference.c` y `src/server.c`: workers físicos, tamaño del buffer de logits, truncado de prompt, normalización de preset, habilitación de Rydberg, parada EOS/marcador y presupuesto de `max_tokens` |

## Compilación y certificados

`build_all.sh` ejecuta, para cada módulo:

```bash
hipatia rattle-runtime/src/<módulo>.rt \
        -o rattle-runtime/build/<módulo>.o --emit-proof
```

La salida `.proof` se valida (`status: VERIFIED`), se copia a
`../proofs/<módulo>.proof` y se resume en `../src/proof_summary.h`, que
alimenta `/v1/proofs`, el panel HIPATIA PROOF STATUS del HUD y `--bench`.

Los `.o` generados y los certificados se regeneran en cada build; los
certificados versionados viven en `../proofs/`.

## Dialecto aceptado por Hipatia

Hipatia compila un subconjunto de Rattle: funciones de nivel superior con
tipos `u32`, `u64`, `bool`, `let` tipado, `if`/`return`, `requires` y
`ensures`. No acepta `use`, `mod`, `pub const` ni módulos con atributos; por
eso los archivos contienen únicamente las funciones certificadas y su
documentación. La lógica del verificador es
`E-Graph + Poly-Solver/Sturm + Fourier-Motzkin + Affine-Intervals` y el
resultado es *fail-closed*: cualquier obligación no demostrada impide emitir
un certificado `VERIFIED`.
