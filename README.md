# Mini TPU — INT8 systolic array accelerator

**RTL design specification and 4–6 week roadmap**

Build a configurable matrix multiplication accelerator in hand-written, synthesizable Verilog-2001. Bring up a 4×4 array first, then elaborate the same RTL as 8×8. Both use signed INT8 operands, INT32 accumulation, and a hand-written AXI4-Lite register interface. The project studies pipelining, multiply–accumulate units (MACs), dataflow, and parallel processing.

## 1. Design contract

| Item | First implementation |
| --- | --- |
| Physical array | Square `P × P` grid with `P=4` or `P=8` selected at elaboration. One processing element (PE) per grid position. |
| Runtime workload | One output tile per start. `A` is `H × K`, `B` is `K × W`, and result `Y` is `H × W`. Use `1 ≤ H,W ≤ P` and `1 ≤ K ≤ 64`. |
| Arithmetic | Signed 8-bit operands, signed 16-bit products, signed 32-bit accumulators and result words. |
| Dataflow | Output-stationary. Each PE holds one partial sum and forwards its operands to neighboring PEs. |
| Host interface | 32-bit AXI4-Lite on the array clock. Load operands, configure tile dimensions, start, poll status, and read results. |
| Baseline | A one-MAC engine with the same arithmetic, tile shapes, and host register map. |

The accelerator implements the integer matrix multiply used in inference. One tile can represent, for example, a block of activations multiplied by trained weights for a dense layer. Keep INT32 results through the first implementation. A later network integration can add bias and requantization using the model’s scale, rounding, and saturation rules.

For a larger `M × K` by `K × N` workload with `K ≤ 64`, the host issues `ceil(M/P) × ceil(N/P)` output tiles. The last row or column tile can be smaller than `P`. Longer inner dimensions need a plan to sum partial tiles across chunks.

Google’s first TPU illustrates why nearby MACs exchange operands directly. Berkeley’s Gemmini describes output-stationary dataflow and banked scratchpads. This project uses those ideas in a small design whose cycle schedule can be traced by hand. [Google TPU architecture](https://cloud.google.com/blog/products/ai-machine-learning/an-in-depth-look-at-googles-first-tensor-processing-unit-tpu) · [Berkeley Gemmini paper](https://arxiv.org/abs/1911.09925)

## 2. How the systolic dataflow works

A PE at row `i` and column `j` owns `Y[i,j]`. It receives an `A` value from its west and a `B` value from its north. On each enabled edge it registers `A` and its valid bit eastward, registers `B` and its valid bit southward, and updates its local accumulator when both operands are valid. Forward the two valids independently. Clear the accumulators and pipeline valids at the start of each run.

Use zero-based indices. Let `t=0` be the rising edge at which the first boundary pair is sampled. The feeder delays row `i` of `A` by `i` cycles and column `j` of `B` by `j` cycles.

```text
West of row i at edge t  : present A[i,t−i] if 0 ≤ t−i < K
North of col j at edge t : present B[t−j,j] if 0 ≤ t−j < K

A[i,k] reaches PE(i,j) at edge (i+k)+j
B[k,j] reaches PE(i,j) at edge (j+k)+i
Both arrive at edge t = i+j+k
```

Drive invalid bubbles outside each stream’s valid range and keep inactive boundary rows or columns invalid. Once the first pair is issued, advance every cycle through the last active PE’s final MAC. Preload the input scratchpads and account for synchronous memory read latency in the feeder so the boundary schedule remains fixed.

**What to find in a waveform.** Follow a single activation across a row and a single weight down a column. At their intersection, point to both valid bits and confirm the two operands have the same `k` index. Then count exactly `K` accumulator updates in each active PE.

## 3. Arithmetic and performance formulas

```text
Y[i,j]     = sum of A[i,k] × B[k,j] for k = 0 through K−1
MACs       = H × W × K
t_last     = (H−1) + (W−1) + (K−1) = H + W + K − 3
T_wave     = t_last + 1 = H + W + K − 2 clock edges
MAC/cycle  = (H × W × K) / T_wave
Utilization = (H × W × K) / (P² × T_wave)
Peak MAC/s  = P² × f_clk
```

`T_wave` includes fill and drain within the array. It starts with the first boundary issue and ends with the last active MAC, counting both edges. Configuration, bank-read priming before the first issue, completion control, and AXI traffic have their own measured overhead. The peak assumes one MAC per PE per cycle. If reporting operations per second, count one multiply and one add per MAC and say so.

| Full tile workload | Useful MACs | Ideal one-MAC cycles | Systolic wavefront cycles | Average MAC/cycle | Array utilization |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P=H=W=4, K=4` | 64 | 64 | 10 | 6.40 | 40.0% |
| `P=H=W=8, K=8` | 512 | 512 | 22 | 23.27 | 36.4% |
| `P=H=W=8, K=64` | 4,096 | 4,096 | 78 | 52.51 | 82.1% |

The one-MAC column assumes one tap per clock and excludes controller overhead. For comparisons between array sizes, also run the same `H,W,K` on both. The rows above use different workloads to illustrate how fill and drain affect throughput.

**Signed arithmetic.** An INT8 operand is in `[−128, 127]`. A product is in `[−16,256, 16,384]`. Explicitly sign-extend each product to 32 bits before addition. At `K=64`, the maximum sum is `64 × 16,384 = 1,048,576`, which fits in signed INT32. Test `−128 × −128` and `−128 × 127` to catch sign and width mistakes.

## 4. Work a 2×2 example by hand

Use a 2×2 active tile on the array with `K=2`. This example exercises skew, both forwarding directions, and the final delayed MAC.

```text
    [1  2]       [5  6]       [19  22]
A = [3  4]   B = [7  8]   Y = [43  50]
```

| Edge `t` | West input by row | North input by column | PE accumulator updates |
| ---: | --- | --- | --- |
| 0 | `[1, –]` | `[5, –]` | `(0,0): +5 → 5` |
| 1 | `[2, 3]` | `[7, 6]` | `(0,0): +14 → 19`, `(0,1): +6 → 6`, `(1,0): +15 → 15` |
| 2 | `[–, 4]` | `[–, 8]` | `(0,1): +16 → 22`, `(1,0): +28 → 43`, `(1,1): +18 → 18` |
| 3 | `[–, –]` | `[–, –]` | `(1,1): +32 → 50` |

An en dash is an invalid bubble. PE `(1,1)` still computes at edge 3 because its final operands were in flight. The four edges agree with `T_wave = 2 + 2 + 2 − 2 = 4`.

## 5. Operand banks and AXI integration

Use `P` banks for `A`, one per row, and `P` for `B`, one per column. Each bank holds 64 signed bytes. Store `A[i,k]` in bank `i` at index `k` and `B[k,j]` in bank `j` at index `k`. This supplies up to `H + W` bytes per issue edge with at most one read per active bank. The wavefront reads `HK + KW` operand bytes per tile. At `P=8`, the two staging memories hold 1,024 bytes total. Result reads select the held PE accumulators.

| Byte offset from base | Access | Meaning |
| --- | --- | --- |
| `0x0000` | Write | `CONTROL`. Write bit 0 as 1 to start when idle with valid dimensions. |
| `0x0004` | Read | `STATUS`. Bit 0 is `busy`, bit 1 is `done`. |
| `0x0008` | Read/write | `K_LEN`. Bits `[6:0]` hold `K`, legal range 1–64. |
| `0x000C` | Read/write | `SHAPE`. Bits `[3:0]` hold `H` and bits `[7:4]` hold `W`. |
| `0x1000 + 4(64i+k)` | Write | `A[i,k]` in `WDATA[7:0]`. |
| `0x2000 + 4(64j+k)` | Write | `B[k,j]` in `WDATA[7:0]`. |
| `0x3000 + 4(Pi+j)` | Read | Full signed INT32 `Y[i,j]`, valid after `done`. |

The two operand regions use a fixed bank stride of 64 words. The output row stride is `P` words, even for a partial tile. For the worked example on `P=4`, read offsets `0x3000`, `0x3004`, `0x3010`, and `0x3014` in that order.

**Host sequence.** Assert `ARESETn` low and release it synchronously to `ACLK`. Reset clears transaction and run state. Write dimensions and every active operand, write `CONTROL.start`, poll `STATUS.done`, then read all active results. Each accepted start clears `done` and sets `busy`. Publish `done` after the final accumulation edge when results are stable, and hold the results until the next accepted start or reset.

**Protocol practice.** A channel transfers on a rising edge with both `VALID` and `READY` asserted. Buffer the AXI write address (`AW`) and write data (`W`) independently. Commit once after both handshakes and hold the write response (`B`) through backpressure. Capture a read address (`AR`) and hold read data and response (`R`) until accepted. Use one outstanding read and one outstanding write, with registered state separating inputs from outputs. The low-byte strobe qualifies writable fields. Return `SLVERR` for invalid addresses, directions, dimensions on start, a result read before completion, or a start or configuration/operand write while busy. Check every response in the testbench. [Arm AXI channel transfers](https://developer.arm.com/documentation/102202/0300/Channel-transfers-and-transactions)

## 6. Verification and optimization

| Check | Evidence to collect |
| --- | --- |
| PE arithmetic | Signed multiply and sign extension, valid gating, clear, forwarding delay, and accumulated extrema. |
| Array correctness | Match the 2×2 edge trace, then compare every result against an integer reference for zero, identity, mixed signs, extremes, and seeded random matrices. Include `K=1`, `K=64`, partial tiles, consecutive runs, and both elaboration sizes. |
| AXI correctness | AW first, W first, both together, B and R stalls, low-byte masks, invalid accesses, busy-start rejection, and reset during a partial transaction or run. Check one response per request and one run per accepted start. |
| Performance | Record first-issue to last-MAC edges, start to done, and end-to-end cycles from the first preload transfer to the last result read. Use the same manager timing and polling for both architectures. |
| FPGA implementation | Use the same part, constraints, and tool settings. Report LUTs, flip-flops, DSPs, block RAM, post-route worst negative slack, and the critical path. Record estimated or measured power if available. |

Convert a measured latency using `time_s = cycles / f_clk` and report useful throughput as `H × W × K / time_s` MAC/s. Measure core and end-to-end speeds separately. AXI preload needs `HK + KW` operand writes, and readback needs `HW` reads plus the status polls. At small tile sizes, bus overhead may dominate even when the array meets its compute target.

Tune only after measuring. Check whether operand banks inferred as expected and can feed all lanes. Inspect the PE multiply–add path and result read mux for timing bottlenecks. A registered result mux can add AXI read latency. Pipelining the MAC can change the cycle model and must preserve the accumulation feedback and matching valid delays. Rerun the same correctness tests and record the hardware cost of each change. [AMD timing closure guide](https://docs.amd.com/r/en-US/ug949-vivado-design-methodology/Applying-Common-Timing-Closure-Techniques)

## 7. Roadmap and completion criteria

| Week | Build and checkpoint |
| --- | --- |
| 1 | Write and simulate one signed PE in Verilog-2001. Explain the product width, sign extension, accumulator update, and forwarded valids in a waveform. |
| 2 | Build the feeder and grid. Reproduce the 2×2 trace, then verify 4×4 and edge tiles. Confirm the wavefront edge count and `K` updates per active PE. |
| 3 | Write the AXI4-Lite subordinate and a testbench manager. Trace an address-first write with a stalled B response. Complete one full preload, start, poll, and result readback. |
| 4 | Build the one-MAC baseline and compare it with the 4×4 array on the same workloads. Simulate and run both through the selected FPGA implementation flow. |
| 5 | Elaborate and verify 8×8 with the same RTL. Check scratchpad banking, area, throughput, and post-route timing on matched workloads. |
| 6 | Tune the measured bottleneck, rerun regression, and write the final comparison with a waveform and resource table. |

The four-week milestone is a verified 4×4 core with an AXI readback demo and baseline comparison. The full project is complete when the same RTL also verifies at 8×8, both sizes match the integer reference, and the report separates measured compute speed, AXI overhead, and FPGA cost. Pick the target FPGA before setting clock and resource goals.

**Design status.** This is the proposed architecture and roadmap. Cycle counts are derived from the stated schedule. RTL, timing, and resource measurements are pending.
