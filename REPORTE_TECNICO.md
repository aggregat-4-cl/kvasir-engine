# KVASIR ENGINE v1.1 — KV-Cache & Rydberg Precision

Copyright (c) 2026 Aggregat 4 (Chile). SPDX-License-Identifier: Apache-2.0.

## Resultado ejecutivo

La revisión actualiza y vuelve a compilar el kernel HOLLE para Linux y
Windows GNU, aprueba sus suites de pruebas, calibra el preset `balanced` al
margen `rel_l2 < 1.5e-3`, verifica los cuatro módulos Rattle con Hipatia y
construye los artefactos Linux/PE32+ con flags estrictos. Los endpoints de
catálogo local, carga y descarga de modelos y la UI ya estaban implementados;
se verificó su servicio HTTP y se actualizaron etiquetas/versionado.

**Implementación incremental completada**: `HolleKvCache` almacena K y V por
capa/cabeza/posición, `Engine::forward_step` calcula Q/K/V sólo para el token
actual y atiende causalmente sobre el prefijo existente. `kvasir_generate_stream`
reinicia el caché al inicio de sesión, ejecuta prefill paso a paso y genera cada
nuevo token sin reenviar el historial. La equivalencia Rust con el forward
completo quedó comprobada con `rel_l2=2.428e-7` en el fixture Qwen sintético.

## Kernel HOLLE

Se ejecutaron:

```text
cargo test --release --features hosted  -> 16 tests passed
cargo test                              -> 16 tests passed
cargo build --release                   -> OK (Linux x86-64)
cargo build --release --target x86_64-pc-windows-gnu -> OK
```

La prueba nueva `balanced_rydberg_respects_strict_relative_error_budget`
comprueba error relativo menor que `1.5e-3` en fixtures compact, Llama y Qwen
sintéticos. El preset `balanced` se ajustó de `base_threshold=0.13` a `0.04`.
En el benchmark release (cinco repeticiones, modelo de pesos sintéticos):

| Harness | `rel_l2` medido | Sparsity | Mediana 1 participante |
|---|---:|---:|---:|
| Compacto H=128/I=256/L=4, seq=8 | `9.721e-4` | 0.1152 | 802.0 µs |
| Grande H=256/I=512/L=4, seq=8 | `1.049e-3` | 0.1202 | 3450.3 µs |

Son mediciones del harness sintético del kernel, no del GGUF Qwen2.5-1.5B.
El rendimiento fue variable con 2/4 participantes en este host compartido; no
se interpreta como aceleración universal. Los estáticos fueron regenerados:

- `holle-math-kernel/target/release/libholle_math_kernel.a`
- `holle-math-kernel/target/x86_64-pc-windows-gnu/release/libholle_math_kernel.a`

## Rattle / Hipatia

`./build_all.sh` ejecutó Hipatia 1.0.0 `--emit-proof` sobre los cuatro módulos.
Los cuatro certificados indican `VERIFIED (fail-closed)`, total **26
funciones** (6 GGUF, 6 tokenizer, 5 card loader, 9 inference). Se añadieron:

- `rt_kv_pos_valid(pos, max_ctx)`
- `rt_kv_slice_fits(offset, bytes, cap)`

Los contratos protegen comprobaciones de posición/contexto y extensión sin
sumar `offset + bytes`. Se llaman desde la generación para validar el límite
de posición y la rebanada de logits. Hipatia emitió los `.o`, regeneró
`proofs/*.proof` y `src/proof_summary.h`.

El caché se reinicia al inicio de `kvasir_generate_stream`; al cargar un modelo
nuevo o descargar y cargar uno, `kvasir_model_load` libera/reasigna el caché
junto con el engine. El reinicio y reasignación están protegidos por el mutex
de generación del servidor.

## HUD, API y empaquetado

Las rutas autónomas ya están registradas en `src/server.c`:

- `GET /v1/models/local` escanea `./models/`, `~/ia_local/Modelos/` y `.`.
- `POST /v1/models/load` hace hot-swap del GGUF cargado.
- `POST /v1/models/download` descarga en `./models/` y el watcher intenta
  cargarlo al completarse.
- `GET /v1/models/download/status` informa estado y bytes/progreso.

La HUD conserva sus recursos/logos y ahora muestra `[ OFFLINE .GGUF ]` y
`[ ONLINE URL ]`; la barra de descarga usa `#00E5FF`. Respuestas comprobadas
con curl contra el servidor sin modelo (todas HTTP 200):

| Ruta | HTTP | Bytes |
|---|---:|---:|
| `/` | 200 | 49,823 |
| `/assets/kvasir-logo.png` | 200 | 154,148 |
| `/assets/othila-logo.png` | 200 | 171,487 |
| `/v1/models/local` | 200 | 446 |
| `/v1/telemetry` | 200 | 723 |
| `/v1/proofs` | 200 | 461 |

`./build_all.sh` finalizó correctamente y con cero diagnósticos de compilación
C bajo `-Wall -Wextra -Wpedantic -Wshadow -Werror`. El generador de UI usa un
literal mayor que el mínimo de 4095 caracteres de ISO C; se desactiva solamente
`-Woverlength-strings`, porque GCC admite correctamente esa extensión. Artefactos:

- `dist/kvasir-engine`: ELF64 x86-64 estático, 2,723,480 bytes.
- `~/.local/bin/kvasir-engine`: copia instalada del ELF.
- `dist/kvasir-engine.exe`: PE32+ x86-64 de `rattle-elf2exe`, 2,760,704 bytes.

## Pendientes / límites de esta auditoría

1. **Benchmark de modelo externo**: no se ejecutó ni se buscó un modelo externo.
   No se atribuyen `tok/s` o `rel_l2` reales a Qwen u otros GGUF externos.
2. **Qwen2.5-1.5B real**: no hay ningún GGUF de ese modelo en `models/` ni se
   encontró en el repositorio. No se descargó un modelo multi-GB sin URL/version
   concretas ni se midieron `tok/s` o `rel_l2` sobre él.
3. **Sanitizers**: el runtime C, enlazado con los objetos certificados y el
   kernel, se compiló con `-fsanitize=address,undefined` y se ejecutó con
   `detect_leaks=1`, `abort_on_error=1` y `halt_on_error=1` sobre
   `models/kvasir_test.gguf`: 4 tokens generados, sin reporte ASan/UBSan/leaks.
   El archivo Rust estático no se recompiló con instrumentación.
4. **Descarga online autónoma**: el endpoint funciona desde el HUD, pero
   `src/download.c` delega la transferencia al ejecutable del sistema `curl`
   (fallback `wget`); no es una implementación HTTP/TLS embebida y no cumple
   estrictamente “sin herramientas externas”.
5. **Espejo GitHub**: se sincronizó `~/kvasir-engine-github-upload/` desde las
   fuentes, excluyendo targets, dist, objetos, GGUF y ejecutables. El espejo
   incluye la auditoría y deja explícitos los pendientes; no debe publicarse
   como una implementación KV completa.

## Versiones y archivos principales

- Versión reportada por el ejecutable: `1.1 — KV-Cache & Rydberg Precision`.
- Fuentes de generación/UI: `src/inference.c`, `src/server.c`, `src/download.c`,
  `src/ui.html` (el `src/ui.c` se regenera con el build).
- Runtime formal: `rattle-runtime/src/inference.rt` y certificados `proofs/`.
- Kernel y prueba de precisión: `holle-math-kernel/src/liquid_tetra.rs`,
  `holle-math-kernel/tests/architecture.rs`.
