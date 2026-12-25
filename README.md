<p align="center">
  <img src="assets/kvasir-logo.png" alt="KVASIR ENGINE" width="220">
</p>

<h1 align="center">KVASIR ENGINE v1.1 — KV-Cache & Rydberg Precision</h1>
<p align="center"><strong>Hölle Liquid-Tetrahedral Math Kernel · Rattle Runtime · Hipatia Certified</strong><br>
<em>Othila AIOS · Aggregat 4 — Santiago, Chile</em></p>

<p align="center">
  <img src="assets/othila-logo.png" alt="OTHILA AIOS" width="140">
</p>

---

## Visión general

KVASIR Engine es un motor de inferencia local para modelos GGUF v2/v3 con
interfaz HUD/API de grado aeroespacial (**Othila AIOS**). Combina tres capas:

1. **Hölle Liquid-Tetrahedral Kernel** (`holle-math-kernel/`): kernel
   matemático `#![no_std]` en Rust para x86-64 con malla tetraédrica líquida,
   bloqueo de Rydberg adaptativo, caché `.holle_tetra` y pool de workers
   lock-free. Se reutiliza su archivo estático ya compilado
   (`holle-math-kernel/target/release/libholle_math_kernel.a`).
2. **Rattle Runtime** (`rattle-runtime/src/*.rt`): cuatro módulos con
   contratos formales (`requires` / `ensures`) compilados de forma real por
   **hipatia 1.0.0** con `--emit-proof`. Los objetos nativos resultantes se
   enlazan dentro del binario final y las llamadas certificadas se ejecutan en
   las rutas reales de carga GGUF, tokenización, tarjetas de identidad e
   inferencia.
3. **Hipatia Theorem Prover**: compilador y demostrador *fail-closed* que
   emite los certificados en `proofs/*.proof` con lógica
   `E-Graph + Poly-Solver/Sturm + Fourier-Motzkin + Affine-Intervals`.

No hay simulaciones ni mocks: la generación es real (forward del kernel Hölle
sobre pesos moldeados), el streaming SSE emite token por token desde el
callback de generación y el HUD consume la telemetría real del motor.

## Certificación Hipatia

| Módulo Rattle | Funciones certificadas | Objeto enlazado | Certificado |
|---|---:|---|---|
| `gguf_loader.rt` | 6 | `rattle-runtime/build/gguf_loader.o` | `proofs/gguf_loader.proof` |
| `tokenizer.rt` | 6 | `rattle-runtime/build/tokenizer.o` | `proofs/tokenizer.proof` |
| `card_loader.rt` | 5 | `rattle-runtime/build/card_loader.o` | `proofs/card_loader.proof` |
| `inference.rt` | 9 | `rattle-runtime/build/inference.o` | `proofs/inference.proof` |

**Total: 4/4 módulos, 26 funciones, estado `VERIFIED (fail-closed)`** con
hipatia 1.0.0. El script `build_all.sh` recompila cada `.rt`, verifica que el
certificado contenga `status: VERIFIED`, copia los `.proof` a `proofs/` y
genera `src/proof_summary.h` (consumido por el servidor, `/v1/proofs`, el HUD
y `--bench`).

Funciones certificadas integradas en el runtime C:

- **GGUF**: `rt_gguf_block_elems`, `rt_gguf_block_bytes`,
  `rt_gguf_tensor_bytes`, `rt_gguf_extent_fits`, `rt_gguf_header_ok`,
  `rt_gguf_aligned` (tabla de bloques, producto bloques→bytes, cabecera
  mágica/versión/límites, alineación de la sección de datos y guarda de
  extensión antes de desmapear/decuantizar).
- **Tokenizador**: `rt_token_id_valid`, `rt_token_bpe_better`,
  `rt_token_special_better`, `rt_token_ctx_keep`, `rt_token_ctx_drop`,
  `rt_token_vocab_ok`.
- **Tarjetas**: `rt_card_template_kind`, `rt_card_count_ok`,
  `rt_card_depth_ok`, `rt_card_depth_within`, `rt_card_system_within`
  (selección ChatML/Llama-3 y límites de profundidad/arreglos).
- **Inferencia**: `rt_inference_choose_threads`, `rt_inference_logits_need`,
  `rt_inference_ctx_drop`, `rt_inference_preset_normalize`,
  `rt_inference_rydberg_enabled`, `rt_inference_is_stop`,
  `rt_inference_budget_ok`, `rt_kv_pos_valid`, `rt_kv_slice_fits` (guards
  certificados de posición y límites de slices usados por inferencia).

## Othila-Kvasir HUD y API HTTP

```bash
kvasir-engine --model MODEL.gguf [--card CARD.json] --serve [--port 8080]
```

`--ui` es un alias de `--serve`. El servidor escucha en `0.0.0.0:8080` y usa
un hilo por conexión (pthread en Linux, `CreateThread` en Windows) con un
mutex de generación, de modo que la telemetría y el ABORT siguen respondiendo
durante una generación.

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/` | HUD Othila-Kvasir (HTML/CSS/JS embebido en `src/ui.c`) |
| GET | `/assets/kvasir-logo.png` | Logo oficial Ansuz (`image/png`) |
| GET | `/assets/othila-logo.png` | Logo oficial Othala (`image/png`) |
| GET | `/v1/models` | Lista de modelos en formato OpenAI |
| GET | `/v1/models/local` | Escanea GGUF en `./models/`, `~/ia_local/Modelos/` y `.` |
| POST | `/v1/models/load` | Carga local en caliente (`{"path":"...gguf"}`) |
| POST | `/v1/models/download` | Descarga URL HTTP/HTTPS a `./models/` y carga al finalizar |
| GET | `/v1/models/download/status` | Estado, bytes y progreso de descarga |
| GET | `/v1/telemetry` | `tok/s`, `GB/s`, sparsity, tier SIMD, historial de 30 tokens, modelo/tarjeta/caché, estado de proofs |
| GET | `/v1/proofs` | Resumen de certificados Hipatia |
| GET | `/v1/card` | Tarjeta de identidad activa en JSON |
| POST | `/v1/chat/completions` | Generación real; `stream:true` emite SSE token por token con métricas `kvasir_metrics` |
| POST | `/v1/load` | Carga en caliente de otro GGUF |
| POST | `/v1/load_card` | Carga en caliente de tarjeta JSON |
| POST | `/v1/rydberg` | Cambia el preset Rydberg en caliente (`off/default/balanced/aggressive`) |
| POST | `/v1/abort` | Aborta la generación en curso |

La descarga HTTP/HTTPS del endpoint en esta versión usa `curl` del sistema,
con fallback a `wget`; para usarla el host debe proporcionar uno de ellos.

El HUD sigue la especificación Othila-Kvasir: fondo `#03060A` con malla SVG
tetraédrica inline (`#0A1926`, opacidad 0.35, 1px), paneles
`rgba(5,13,22,0.86)` con `backdrop-filter: blur(14px)`, borde
`1px solid rgba(0,229,255,0.35)`, radio 2px y esquinas cian de 6px; colores
`#00E5FF`, `#008394`, `#F0F6FC`, `#6E859B`, `#00E676`; tipografía Inter para
títulos en mayúsculas con tracking 0.22em (título superior 0.28em) y JetBrains
Mono 13px/1.55 para consola; barra superior de 48px; `100vh` sin scroll global;
grilla `300px 1fr 310px` con gap y padding de 12px.

- **Izquierda**: Model & Card Vault (pestañas `[ OFFLINE .GGUF ]` / `[ ONLINE URL ]`,
  catálogo local, carga/descarga con barra cian y rutas de tarjeta), insignia de
  caché `.holle_tetra` HIT/COLD MOLD, control segmentado Rydberg OFF/Default/
  Balanced/Aggressive, sliders de temperatura, top-p, contexto y threads).
- **Centro**: terminal `kvasir:>` con historial, bloques de código con botón
  COPY, Enter = TRANSMIT, Shift+Enter = salto de línea, botones TRANSMIT y
  ABORT.
- **Derecha**: telemetría Hölle (tok/s, GB/s, sparsity %, tier SIMD, gráfico
  SVG de los últimos 30 tokens) y panel HIPATIA PROOF STATUS.
- **Modal ABOUT OTHILA AIOS**: ambos logos oficiales, descripción de la
  arquitectura de tres capas y `© 2026 AGGREGAT 4 — SANTIAGO, CHILE`.

## CLI

```bash
kvasir-engine --model MODEL.gguf [--card CARD.json]
              (--prompt "TEXT" | --interactive | --serve | --bench) [options]
```

| Opción | Descripción |
|---|---|
| `--model PATH` / `-m` | Modelo GGUF v2/v3 (mmap zero-copy) |
| `--card PATH` / `-c` | Tarjeta de identidad JSON |
| `--prompt TEXT` / `-p` | Ejecuta un prompt y termina |
| `--interactive` / `-i` | REPL multi-turno con prompt TrueColor `\x1b[38;2;0;229;255mkvasir:>\x1b[0m` y barra de métricas en vivo (tok/s, tokens, sparsity, ms de forward). Comandos `/exit`, `/quit`, `/clear`, `/reset`, `/help` |
| `--serve` / `--ui` | Inicia HUD + API HTTP |
| `--port N` | Puerto del servidor (por defecto 8080) |
| `--bench` | Tabla oficial de diagnóstico de hardware y benchmark del modelo (`--bench` sin `--model` diagnostica solo el hardware) |
| `--ctx N` | Ventana de contexto en tokens (por defecto 2048, acotada al modelo) |
| `--threads N` / `-t` | Workers (por defecto núcleos físicos vía CPUID; `0` = auto) |
| `--rydberg PRESET` | `off \| default \| balanced \| aggressive` (por defecto `default`) |
| `--temp`, `--top-p`, `--top-k`, `--repeat-penalty`, `--max-tokens`, `--seed` | Muestreo |
| `--cache-dir DIR`, `--no-cache` | Ubicación de `.holle_tetra` y desactivación de caché |
| `--verbose`, `--version`, `--help` | Misceláneos |

## Build

Requisitos: `gcc`, `python3`, `~/.local/bin/hipatia` (hipatia 1.0.0),
`~/.local/bin/rattle-elf2exe` y el archivo estático existente
`holle-math-kernel/target/release/libholle_math_kernel.a`. El kernel **no se
recompila** en el flujo de producción.

```bash
./build_all.sh
```

Pasos del script:

1. Compila `rattle-runtime/src/{gguf_loader,tokenizer,card_loader,inference}.rt`
   con `hipatia <módulo>.rt -o rattle-runtime/build/<módulo>.o --emit-proof`.
2. Verifica `status: VERIFIED` en cada certificado, los copia a `proofs/` y
   genera `src/proof_summary.h`.
3. Enlaza estáticamente los objetos Hipatia + fuentes C (`src/util.c`,
   `gguf.c`, `tokenizer.c`, `card.c`, `inference.c`, `server.c`, `ui.c`,
   `assets_data.c`, `main.c`) + `libholle_math_kernel.a` →
   `dist/kvasir-engine` (ELF64 x86-64 estático).
4. Instala `~/.local/bin/kvasir-engine`.
5. Empaqueta el ELF en `dist/kvasir-engine.exe` (PE32+ consola x86-64) con
   `rattle-elf2exe` (puente ELF64→Win32 de Aggregat 4; no es un compilador).

Si falta el archivo del kernel, el script lo indica y se puede regenerar una
vez con `cargo build --release --manifest-path holle-math-kernel/Cargo.toml`.

## Estructura del repositorio

| Ruta | Rol |
|---|---|
| `assets/` | Logos oficiales Ansuz (Kvasir) y Othala (Othila) |
| `build_all.sh` | Build de producción v1.1.0 (Hipatia + kernel + ELF + PE32+) |
| `src/` | Runtime C11 portable, HUD embebido, servidor HTTP/API, CLI |
| `rattle-runtime/` | Módulos Rattle certificados (`src/*.rt`) y `README.md` |
| `proofs/` | Certificados Hipatia `.proof` de los 4 módulos |
| `holle-math-kernel/` | Kernel Rust `no_std`, header C y archivo estático compilado |
| `include/` | Header C `holle_math_kernel.h` |
| `tests/` | Suite de pruebas del kernel Hölle |
| `examples/` | Ejemplos del kernel (`benchmark.rs`, `c_smoke.c`) |
| `tools/make_test_model.py` | Genera el GGUF sintético y la tarjeta de validación |
| `dist/` | Artefactos generados (no versionados) |
| `README.md`, `REPORTE_TECNICO.md` | Documentación |
| `LICENSE`, `CITATION.cff`, `.gitignore` | Licencia Apache-2.0, citación y exclusiones |

## Validación

Host de validación: Intel i5-6200U, 2 núcleos físicos / 4 lógicos, AVX2+FMA
(tier 2, clústeres de 16 nodos, L1D 32 KiB, L2 256 KiB).

- **Certificación**: 4/4 módulos `VERIFIED (fail-closed)`, 26 funciones
  (Hipatia 1.0.0; incluye guards KV de rango/slice).
- **Endpoints** (modelo sintético + tarjeta Jarvis): `GET /` 200
  `text/html`, `/assets/kvasir-logo.png` 200 `image/png`,
  `/assets/othila-logo.png` 200 `image/png`, `/v1/models` 200 JSON,
  `/v1/telemetry` 200 JSON, `/v1/proofs` 200 JSON, `/v1/card` 200 JSON.
- **SSE real**: los eventos `data:` llegan escalonados (~41 ms/token en el
  modelo sintético, ~20-22 tok/s), cada uno con `delta.content` y
  `kvasir_metrics`; termina en `finish_reason: "stop"` y `data: [DONE]`.
- **ABORT**: `/v1/abort` detiene el streaming en curso y la telemetría vuelve
  a `generating: false`.
- **CLI**: `--prompt`, `--interactive` (prompt TrueColor + barra LIVE),
  `--bench` (tabla de hardware y modelo), `--serve`/`--ui`; caché
  `.holle_tetra` MISS/HIT.
- **Rydberg balanced (harness sintético)**: el benchmark de release midió
  `rel_l2=9.721e-4` (compacto) y `1.049e-3` (grande), bajo el umbral
  `1.5e-3`; prueba automatizada adicional para compact/Llama/Qwen sintéticos.
- **KV-cache incremental**: `holle_kv_alloc/reset/free` y `holle_forward_step`
  hacen prefill y generación token a token sin recalcular el historial.
- **Qwen2.5-1.5B**: no disponible en el árbol de modelos de esta auditoría; no
  se atribuye una métrica nueva de tok/s a ese modelo.
- **ASan/UBSan**: runtime C ejecutado instrumentado con `kvasir_test.gguf`
  (4 tokens), `detect_leaks=1`; sin reportes. El `.a` Rust no se instrumentó.
- **Windows**: `dist/kvasir-engine.exe` (PE32+ empaquetado con
  `rattle-elf2exe`) ejecutado bajo Wine: `--version` y generación completa.
- **Qwen2.5-1.5B**: no se volvió a medir en esta auditoría porque el GGUF no
  está disponible localmente. Las cifras actuales de precisión son del
  benchmark sintético del kernel y no deben extrapolarse al modelo real.

## Licencia

Apache License 2.0. Ver `LICENSE`. © 2026 Aggregat 4 — Santiago, Chile.
